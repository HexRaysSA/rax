//! Single and double precision arithmetic with every rounding mode, default NaNs
//! and flushing to zero.

use super::*;

/// Default NaNs, in FPCR.
const FPCR_DN: u32 = 1 << 25;

/// The element of `esize` bytes that `kind` computes, and its status.
fn compute(kind: FpKind, esize: usize, [a, b, d]: [u64; 3], fpcr: u32) -> (u64, u32) {
    let result = if esize == 4 {
        let [a, b, d] = [a, b, d].map(|x| x as u32);
        fp_three_same_f32_with_fpcr(kind, a, b, d, fpcr).into()
    } else {
        fp_three_same_f64_with_fpcr(kind, a, b, d, fpcr)
    };
    let status = fp_three_same_status_with_fpcr(esize, kind, a, b, d, result, fpcr);
    (result, status)
}

#[test]
fn products_that_round_up_to_a_normal_number_underflow() {
    // The product is 2^-126 - 2^-150, halfway between the largest subnormal and
    // the smallest normal number. FPRound decides tininess before rounding.
    let operands = [0x4aff_ffff, 1, 0];
    for kind in [FpKind::Mul, FpKind::Mulx] {
        assert_eq!(
            compute(kind, 4, operands, 0),
            (0x0080_0000, FPSR_UFC | FPSR_IXC)
        );
    }
    // The largest number below 1.0 times the smallest normal number.
    let operands = [0x3f7f_ffff, 0x0080_0000, 0];
    for kind in [FpKind::Mul, FpKind::Mulx] {
        assert_eq!(compute(kind, 4, operands, FPCR_FZ), (0, FPSR_UFC));
    }
}

#[test]
fn a_flushed_bfloat16_multiply_add_is_not_inexact() {
    // 2^-126 - 2^-160 is tiny before rounding, although the nearest single
    // precision number is the smallest normal number.
    for (insn, name, factor) in [
        (0x2ec2_fc20, "bfmlalb v0.4s, v1.8h, v2.8h", 0x9780),
        (0x0fc2_f020, "bfmlalb v0.4s, v1.8h, v2.h[0]", 0x9780),
        (0x64e2_8020, "bfmlalb z0.s, z1.h, z2.h", 0x9780),
        (0x64e2_a020, "bfmlslb z0.s, z1.h, z2.h", 0x1780),
        (0x64e2_4020, "bfmlalb z0.s, z1.h, z2.h[0]", 0x9780),
    ] {
        for (fpcr, expected) in [
            (0, (0x0080_0000, FPSR_UFC | FPSR_IXC)),
            (FPCR_FZ, (0, FPSR_UFC)),
        ] {
            let mut cpu = create_cpu_with_insn(insn);
            cpu.config.features |= ArmFeatures::BF16 | ArmFeatures::SVE2 | ArmFeatures::SVE2P1;
            cpu.sysregs.el1.cpacr |= 0b11 << 20 | 0b11 << 16; // FPEN and ZEN
            cpu.fpcr = fpcr;
            cpu.v[0] = 0x0080_0000;
            cpu.v[1] = 0x1780;
            cpu.v[2] = factor;
            assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{name}");
            assert_eq!((cpu.v[0], cpu.fpsr), expected, "{name}, FPCR {fpcr:#x}");
        }
    }
}

#[test]
fn default_nans_replace_the_payload_of_an_operand() {
    let operands = [0xffc0_1234, 0x3f80_0000, 0];
    for kind in [FpKind::Add, FpKind::Mul, FpKind::Mulx, FpKind::Mla] {
        assert_eq!(compute(kind, 4, operands, 0), (0xffc0_1234, 0));
        assert_eq!(compute(kind, 4, operands, FPCR_DN), (0x7fc0_0000, 0));
    }
}

/// The host's own instructions, which need no translation on this architecture.
#[cfg(target_arch = "aarch64")]
mod host {
    use super::*;
    use std::arch::asm;

    type Instruction = unsafe fn([u64; 3], u32) -> (u64, u32);

    /// A function that executes `$instruction` on registers `$bank`0 to
    /// `$bank`2, which hold the operands, with the given FPCR.
    macro_rules! instruction {
        ($bank:literal, $view:literal, $instruction:literal) => {{
            unsafe fn execute([a, b, d]: [u64; 3], fpcr: u32) -> (u64, u32) {
                let result: u64;
                let status: u64;
                // SAFETY: The instructions change only the declared registers and
                // FPSR, which inline assembly may change. FPCR has its value again
                // before the block ends.
                unsafe {
                    asm!(
                        concat!("fmov ", $bank, "0, {a", $view, "}"),
                        concat!("fmov ", $bank, "1, {b", $view, "}"),
                        concat!("fmov ", $bank, "2, {d", $view, "}"),
                        "mrs {saved}, fpcr",
                        "msr fpcr, {fpcr}",
                        "msr fpsr, xzr",
                        "isb",
                        $instruction,
                        "mrs {status}, fpsr",
                        "msr fpcr, {saved}",
                        "isb",
                        "fmov {result}, d0",
                        a = in(reg) a,
                        b = in(reg) b,
                        d = in(reg) d,
                        fpcr = in(reg) u64::from(fpcr),
                        saved = out(reg) _,
                        status = out(reg) status,
                        result = out(reg) result,
                        out("v0") _,
                        out("v1") _,
                        out("v2") _,
                        options(nomem, nostack),
                    );
                }
                (result, status as u32)
            }
            execute as Instruction
        }};
    }

    const SINGLE: [(FpKind, Instruction); 8] = [
        (FpKind::Add, instruction!("s", ":w", "fadd s0, s0, s1")),
        (FpKind::Sub, instruction!("s", ":w", "fsub s0, s0, s1")),
        (FpKind::Mul, instruction!("s", ":w", "fmul s0, s0, s1")),
        (FpKind::Div, instruction!("s", ":w", "fdiv s0, s0, s1")),
        (FpKind::Mulx, instruction!("s", ":w", "fmulx s0, s0, s1")),
        (FpKind::Abd, instruction!("s", ":w", "fabd s0, s0, s1")),
        (FpKind::Mla, instruction!("s", ":w", "fmadd s0, s0, s1, s2")),
        (FpKind::Mls, instruction!("s", ":w", "fmsub s0, s0, s1, s2")),
    ];
    const DOUBLE: [(FpKind, Instruction); 8] = [
        (FpKind::Add, instruction!("d", "", "fadd d0, d0, d1")),
        (FpKind::Sub, instruction!("d", "", "fsub d0, d0, d1")),
        (FpKind::Mul, instruction!("d", "", "fmul d0, d0, d1")),
        (FpKind::Div, instruction!("d", "", "fdiv d0, d0, d1")),
        (FpKind::Mulx, instruction!("d", "", "fmulx d0, d0, d1")),
        (FpKind::Abd, instruction!("d", "", "fabd d0, d0, d1")),
        (FpKind::Mla, instruction!("d", "", "fmadd d0, d0, d1, d2")),
        (FpKind::Mls, instruction!("d", "", "fmsub d0, d0, d1, d2")),
    ];

    /// Positive numbers at the boundaries of the format with `fraction` bits.
    fn boundaries(fraction: u32, maximum_exponent: u64) -> Vec<u64> {
        let unit = 1 << fraction;
        let one = (maximum_exponent / 2) << fraction;
        let infinity = maximum_exponent << fraction;
        vec![
            0,
            1,
            unit / 2,
            unit - 1,
            unit,
            unit + 1,
            one - 1,
            one,
            one + 1,
            one + unit,
            one - unit,
            // One half of a unit in the last place of the smallest numbers.
            one + (u64::from(fraction) - 1) * unit,
            one + u64::from(fraction) * unit - 1,
            infinity - 1,
            infinity,
            infinity + 0x123,
            infinity + unit / 2 + 0x456,
        ]
    }

    fn compare(esize: usize, fraction: u32, instructions: &[(FpKind, Instruction)]) {
        let maximum_exponent = (1 << (8 * esize as u32 - 1 - fraction)) - 1;
        let positive = boundaries(fraction, maximum_exponent);
        let sign = 1 << (8 * esize - 1);
        let values: Vec<u64> = positive.iter().flat_map(|x| [*x, x | sign]).collect();
        // Every pair, and a third operand that takes all values in turn.
        let third = |index: usize| values[index * 7 % values.len()];
        for (index, (a, b)) in values
            .iter()
            .flat_map(|a| values.iter().map(move |b| (*a, *b)))
            .enumerate()
        {
            for control in 0..16 {
                let fpcr = control << 22;
                for (number, (kind, instruction)) in instructions.iter().enumerate() {
                    let operands = [a, b, third(index + index / values.len())];
                    // SAFETY: All instructions belong to the base architecture.
                    let expected = unsafe { instruction(operands, fpcr) };
                    let actual = compute(*kind, esize, operands, fpcr);
                    assert_eq!(
                        actual, expected,
                        "instruction {number}, operands {operands:#x?}, FPCR {fpcr:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn single_precision_matches_the_host() {
        compare(4, 23, &SINGLE);
    }

    #[test]
    fn double_precision_matches_the_host() {
        compare(8, 52, &DOUBLE);
    }
}
