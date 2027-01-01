//! Floating-point instructions with values of FPCR other than zero. The expected
//! results and FPSR follow the pseudocode of Arm DDI 0487.

use super::encodings::permit_vectors;
use super::*;
use crate::aarch64::execute::math::{FPSR_DZC, FPSR_IDC, FPSR_IOC, FPSR_IXC};
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

const PLUS_INFINITY: u32 = 1 << 22;
const MINUS_INFINITY: u32 = 2 << 22;
const ZERO: u32 = 3 << 22;
const FLUSH: u32 = 1 << 24;
const DEFAULT_NAN: u32 = 1 << 25;
const ALTERNATE: u32 = 1 << 1;

/// An instruction that writes V0, with the values of V1 and V2.
struct Case {
    name: &'static str,
    word: u32,
    operands: [u128; 2],
    /// FPCR, V0 and FPSR.
    results: &'static [(u32, u128, u32)],
}

/// `lane` in both doublewords.
const fn twice(lane: u64) -> u128 {
    (lane as u128) << 64 | lane as u128
}

/// `lane` in all four words.
const fn four(lane: u32) -> u128 {
    twice((lane as u64) << 32 | lane as u64)
}

const CASES: &[Case] = &[
    Case {
        // The square of 1 + 2^-10 is 1 + 2^-9 + 2^-20. The product is negated
        // after rounding.
        name: "fnmul h0, h1, h2",
        word: 0x1ee2_8820,
        operands: [0x3c01, 0x3c01],
        results: &[
            (0, 0xbc02, FPSR_IXC),
            (PLUS_INFINITY, 0xbc03, FPSR_IXC),
            (MINUS_INFINITY, 0xbc02, FPSR_IXC),
            (ZERO, 0xbc02, FPSR_IXC),
        ],
    },
    Case {
        // A small number minus the largest one. The absolute value is taken after
        // rounding.
        name: "fabd h0, h1, h2",
        word: 0x7ec2_1420,
        operands: [0x292b, 0x7bff],
        results: &[
            (0, 0x7bff, FPSR_IXC),
            (PLUS_INFINITY, 0x7bfe, FPSR_IXC),
            (MINUS_INFINITY, 0x7bff, FPSR_IXC),
            (ZERO, 0x7bfe, FPSR_IXC),
        ],
    },
    Case {
        // A subnormal number by zero.
        name: "fdiv d0, d1, d2",
        word: 0x1e62_1820,
        operands: [1, 0],
        results: &[
            (0, 0x7ff0_0000_0000_0000, FPSR_DZC),
            (FLUSH, 0x7ff8_0000_0000_0000, FPSR_IOC | FPSR_IDC),
        ],
    },
    Case {
        // A subnormal number and 1, both by zero.
        name: "fdiv v0.2d, v1.2d, v2.2d",
        word: 0x6e62_fc20,
        operands: [0x3ff0_0000_0000_0000 << 64 | 1, 0],
        results: &[
            (0, twice(0x7ff0_0000_0000_0000), FPSR_DZC),
            (
                FLUSH,
                0x7ff0_0000_0000_0000 << 64 | 0x7ff8_0000_0000_0000,
                FPSR_IOC | FPSR_DZC | FPSR_IDC,
            ),
        ],
    },
    Case {
        name: "ucvtf v0.4s, v1.4s",
        word: 0x6e21_d820,
        operands: [1 << 32, 0],
        results: &[
            (0, 0x3f80_0000 << 32, 0),
            (MINUS_INFINITY, 0x3f80_0000 << 32, 0),
        ],
    },
    Case {
        name: "scvtf v0.2d, v1.2d",
        word: 0x4e61_d820,
        operands: [1 << 64, 0],
        results: &[(MINUS_INFINITY, 0x3ff0_0000_0000_0000 << 64, 0)],
    },
    Case {
        // 1.5
        name: "frinti v0.4s, v1.4s",
        word: 0x6ea1_9820,
        operands: [four(0x3fc0_0000), 0],
        results: &[
            (0, four(0x4000_0000), 0),
            (PLUS_INFINITY, four(0x4000_0000), 0),
            (MINUS_INFINITY, four(0x3f80_0000), 0),
            (ZERO, four(0x3f80_0000), 0),
        ],
    },
    Case {
        name: "frintx v0.2d, v1.2d",
        word: 0x6e61_9820,
        operands: [twice(0x3ff8_0000_0000_0000), 0],
        results: &[
            (PLUS_INFINITY, twice(0x4000_0000_0000_0000), FPSR_IXC),
            (MINUS_INFINITY, twice(0x3ff0_0000_0000_0000), FPSR_IXC),
        ],
    },
    Case {
        // A signaling NaN.
        name: "frintm s0, s1",
        word: 0x1e25_4020,
        operands: [0xff80_0035, 0],
        results: &[
            (0, 0xffc0_0035, FPSR_IOC),
            (PLUS_INFINITY | FLUSH, 0xffc0_0035, FPSR_IOC),
            (DEFAULT_NAN, 0x7fc0_0000, FPSR_IOC),
        ],
    },
    Case {
        name: "frintx d0, d1",
        word: 0x1e67_4020,
        operands: [0x7ff0_0000_0000_0009, 0],
        results: &[
            (0, 0x7ff8_0000_0000_0009, FPSR_IOC),
            (FLUSH, 0x7ff8_0000_0000_0009, FPSR_IOC),
        ],
    },
    Case {
        // A quiet NaN, a signaling NaN, 1.5 and infinity.
        name: "frintp v0.4s, v1.4s",
        word: 0x4ea1_8820,
        operands: [0x7fc0_1234_ff80_0001_3fc0_0000_7f80_0000, 0],
        results: &[
            (0, 0x7fc0_1234_ffc0_0001_4000_0000_7f80_0000, FPSR_IOC),
            (
                DEFAULT_NAN,
                0x7fc0_0000_7fc0_0000_4000_0000_7f80_0000,
                FPSR_IOC,
            ),
        ],
    },
    Case {
        name: "frintx v0.2d, v1.2d",
        word: 0x6e61_9820,
        operands: [0x3ff8_0000_0000_0000 << 64 | 0xfff0_0000_0000_0009, 0],
        results: &[(
            0,
            0x4000_0000_0000_0000 << 64 | 0xfff8_0000_0000_0009,
            FPSR_IOC | FPSR_IXC,
        )],
    },
    Case {
        // A subnormal number and a quiet NaN.
        name: "fcmge v0.4s, v1.4s, v2.4s",
        word: 0x6e22_e420,
        operands: [1, 0x7fc0_0000],
        results: &[
            (0, u128::MAX << 32, FPSR_IOC),
            (FLUSH, u128::MAX << 32, FPSR_IOC | FPSR_IDC),
        ],
    },
    Case {
        name: "fadd d0, d1, d2",
        word: 0x1e62_2820,
        operands: [1, 0x3ff0_0000_0000_0000],
        results: &[
            (0, 0x3ff0_0000_0000_0000, FPSR_IXC),
            (PLUS_INFINITY, 0x3ff0_0000_0000_0001, FPSR_IXC),
            (FLUSH, 0x3ff0_0000_0000_0000, FPSR_IDC),
            (FLUSH | PLUS_INFINITY, 0x3ff0_0000_0000_0000, FPSR_IDC),
        ],
    },
    Case {
        name: "fcvtps v0.2d, v1.2d",
        word: 0x4ee1_a820,
        operands: [1, 0],
        results: &[(0, 1, FPSR_IXC), (FLUSH, 0, FPSR_IDC)],
    },
    Case {
        name: "fneg d0, d1",
        word: 0x1e61_4020,
        operands: [0x7ff8_0000_0000_0001, 0],
        results: &[
            (0, 0xfff8_0000_0000_0001, 0),
            (ALTERNATE, 0x7ff8_0000_0000_0001, 0),
        ],
    },
    Case {
        name: "fabs v0.2d, v1.2d",
        word: 0x4ee0_f820,
        operands: [twice(0xfff8_0000_0000_0001), 0],
        results: &[
            (0, twice(0x7ff8_0000_0000_0001), 0),
            (ALTERNATE, twice(0xfff8_0000_0000_0001), 0),
        ],
    },
    Case {
        name: "fcvt d0, s1",
        word: 0x1e22_c020,
        operands: [0xffc0_1234, 0],
        results: &[
            (0, 0xfff8_0246_8000_0000, 0),
            (DEFAULT_NAN, 0x7ff8_0000_0000_0000, 0),
        ],
    },
    Case {
        name: "fcvt h0, s1",
        word: 0x1e23_c020,
        operands: [0xffc0_2000, 0],
        results: &[(0, 0xfe01, 0), (DEFAULT_NAN, 0x7e00, 0)],
    },
    Case {
        name: "fcvt s0, h1",
        word: 0x1ee2_4020,
        operands: [0xfe01, 0],
        results: &[(0, 0xffc0_2000, 0), (DEFAULT_NAN, 0x7fc0_0000, 0)],
    },
];

fn configure(cpu: &mut AArch64Cpu, case: &Case, fpcr: u32) {
    cpu.fpcr = fpcr;
    cpu.fpsr = 0;
    for (index, value) in case.operands.into_iter().enumerate() {
        cpu.set_simd(1 + index as u8, value);
    }
}

fn setup() -> Setup {
    Setup {
        features: ArmFeatures::armv8_2_base() | ArmFeatures::FP16,
        ..Setup::at(1)
    }
}

/// An AArch64 host may not implement FPCR.AH.
fn is_native(fpcr: u32) -> bool {
    cfg!(target_arch = "x86_64") || fpcr & ALTERNATE == 0
}

#[test]
fn native_results_follow_fpcr() {
    for case in CASES {
        for &(fpcr, result, fpsr) in case.results {
            if !is_native(fpcr) {
                continue;
            }
            let context = format!("{}, FPCR {fpcr:#x}", case.name);
            let cpu = compare_region(&context, setup(), &[case.word], |cpu| {
                configure(cpu, case, fpcr);
            });
            assert_eq!((cpu.v[0], cpu.fpsr), (result, fpsr), "{context}");
            assert_eq!(native_instructions(&cpu), 1, "{context}: native");
        }
    }
}

/// FPCR.NEP, AH and FIZ are RES0 without FEAT_AFP. The host may have it.
#[test]
fn a_cpu_without_feat_afp_ignores_its_controls() {
    let program = [
        0xd51b_4404, // msr fpcr, x4
        0xd53b_4405, // mrs x5, fpcr
        0x1e61_4022, // fneg d2, d1
        0x4ee0_f823, // fabs v3.2d, v1.2d
        0x1e61_c024, // fsqrt d4, d1
        0x1e60_2805, // fadd d5, d0, d0
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff34, // cbnz x20, .-28
    ];
    let quiet = 0xfff8_0000_0000_0001;
    let cpu = compare("alternate handling", Setup::at(1), &program, |cpu| {
        cpu.set_x(4, u64::from(0b111 | FLUSH));
        cpu.set_x(20, 100);
        cpu.set_simd(0, 1 << 64 | 1);
        cpu.set_simd(1, twice(quiet));
    });
    assert_eq!(cpu.get_x(5), u64::from(FLUSH), "FPCR");
    let positive = quiet & !(1 << 63);
    assert_eq!(
        [cpu.v[2], cpu.v[3], cpu.v[4], cpu.v[5]],
        [u128::from(positive), twice(positive), quiet.into(), 0]
    );
    assert_eq!(cpu.fpsr, FPSR_IDC);
}

/// FPSR[31:28] are the condition flags of AArch32. A host without AArch32 does not
/// have them.
#[test]
fn native_code_keeps_the_condition_flags_of_aarch32() {
    let program = [
        0xd53b_4426, // mrs x6, fpsr
        0xd51b_4424, // msr fpsr, x4
        0x1e62_1820, // fdiv d0, d1, d2
        0xd53b_4425, // mrs x5, fpsr
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff74, // cbnz x20, .-20
    ];
    for flags in [0u32, 0x5000_0000, 0xa000_0000, 0xf800_0000] {
        let context = format!("FPSR {flags:#x}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            cpu.fpsr = 0x9000_0000;
            cpu.set_x(4, u64::from(flags));
            cpu.set_x(20, 100);
            cpu.set_simd(1, 1f64.to_bits().into());
            cpu.set_simd(2, 3f64.to_bits().into());
        });
        let expected = flags | FPSR_IXC;
        assert_eq!(cpu.get_x(5), u64::from(expected), "{context}");
        assert_eq!(cpu.get_x(6), u64::from(expected), "{context}, next pass");
        assert_eq!(cpu.fpsr, expected, "{context}");
        assert!(native_instructions(&cpu) > 500, "{context}: native");
    }
}

#[test]
fn code_after_a_change_of_fpcr_uses_the_new_value() {
    // One third, rounded to nearest and in both directions, 100 times.
    let program = [
        0xd51b_4404, // msr fpcr, x4
        0x1e62_1820, // fdiv d0, d1, d2
        0xd51b_4405, // msr fpcr, x5
        0x1e62_1823, // fdiv d3, d1, d2
        0xd51b_441f, // msr fpcr, xzr
        0x1e62_1824, // fdiv d4, d1, d2
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff34, // cbnz x20, .-28
    ];
    let cpu = compare("rounding modes", Setup::at(1), &program, |cpu| {
        cpu.set_x(4, PLUS_INFINITY.into());
        cpu.set_x(5, MINUS_INFINITY.into());
        cpu.set_x(20, 100);
        cpu.set_simd(1, 1f64.to_bits().into());
        cpu.set_simd(2, 3f64.to_bits().into());
    });
    let third = 0x3fd5_5555_5555_5555;
    assert_eq!([cpu.v[0], cpu.v[3], cpu.v[4]], [third + 1, third, third]);
    assert_eq!(cpu.fpsr, FPSR_IXC);
}

/// Native code ends when a CPU with trapped floating-point exceptions enables one.
#[test]
fn a_trap_enable_remains_when_native_code_ends() {
    const DIVIDE_BY_ZERO: u32 = 1 << 9;
    let program = [
        0xd51b_4404, // msr fpcr, x4
        0xd53b_4405, // mrs x5, fpcr
        0xd51b_441f, // msr fpcr, xzr
        0xd53b_4406, // mrs x6, fpcr
        0x1e62_1820, // fdiv d0, d1, d2
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff54, // cbnz x20, .-24
    ];
    let cpu = compare("trap enables", Setup::at(1), &program, |cpu| {
        let identification = cpu.sysregs.aarch32_fp_ids()[0] | 1 << 12;
        let mvfr0 = Aarch64SysRegEncoding::new(3, 0, 0, 3, 0).encode();
        let registers = &mut cpu.sysregs.impl_defined;
        registers.insert(mvfr0, identification.into());
        cpu.clear_jit_cache();
        cpu.set_x(4, (DIVIDE_BY_ZERO | PLUS_INFINITY).into());
        cpu.set_x(20, 100);
        cpu.set_simd(1, 1f64.to_bits().into());
        cpu.set_simd(2, 0);
    });
    let enabled = u64::from(DIVIDE_BY_ZERO | PLUS_INFINITY);
    assert_eq!([cpu.get_x(5), cpu.get_x(6)], [enabled, 0]);
    assert_eq!(cpu.fpsr, FPSR_DZC);
}

/// FPCR.AHP selects the format of halves for conversions of Advanced SIMD and of
/// scalars, but not for those of SVE.
#[test]
fn sve_conversions_have_ieee_halves_whatever_ahp_is() {
    const ALTERNATIVE_HALF: u32 = 1 << 26;
    let program = [
        0xd51b_4404, // msr fpcr, x4
        0x6588_a023, // fcvt z3.h, p0/m, z1.s
        0x6488_a024, // fcvtnt z4.h, p0/m, z1.s
        0x6589_a065, // fcvt z5.s, p0/m, z3.h
        0x6489_a087, // fcvtlt z7.s, p0/m, z4.h
        0x1e23_c022, // fcvt h2, s1
        0x1ee2_4046, // fcvt s6, h2
        0xd51b_441f, // msr fpcr, xzr
        0x6588_a028, // fcvt z8.h, p0/m, z1.s
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_fed4, // cbnz x20, .-40
    ];
    let setup = Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    };
    let infinity = four(0x7f80_0000);
    let cpu = compare("halves", setup, &program, |cpu| {
        permit_vectors(cpu);
        cpu.set_x(4, ALTERNATIVE_HALF.into());
        cpu.set_x(20, 100);
        cpu.set_simd(1, infinity);
        cpu.set_simd(4, 0);
        cpu.set_sve_pred(0, 0xffff);
    });
    assert_eq!([cpu.v[3], cpu.v[8]], [four(0x7c00); 2]);
    assert_eq!(cpu.v[4], four(0x7c00_0000));
    assert_eq!([cpu.v[5], cpu.v[7]], [infinity; 2]);
    // The largest number of the alternative format, 2^17 - 2^5.
    assert_eq!([cpu.v[2], cpu.v[6]], [0x7fff, 0x47ff_e000]);
    assert_eq!(cpu.fpsr, FPSR_IOC);
}
