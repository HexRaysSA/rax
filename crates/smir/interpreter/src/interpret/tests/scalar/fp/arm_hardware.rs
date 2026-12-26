//! Lifted floating-point instructions of AArch64 against the host processor.
//!
//! Every instruction word runs on the host and, lifted, in the interpreter,
//! with the same operands and the same `FPCR`. The results in `V0` and `X0`,
//! the flags and the exceptions in `FPSR` have to agree.

use std::arch::asm;

use super::*;
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::arm::aarch64::Aarch64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};

/// How often each instruction word runs.
const CASES: usize = 1500;

/// Registers that an instruction reads and writes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Registers {
    v: [[u64; 2]; 4],
    x: [u64; 2],
    nzcv: u64,
    fpcr: u64,
    fpsr: u64,
}

/// Runs `WORD` on the host. It may write `V0`, `X0`, `NZCV` and `FPSR`.
fn execute<const WORD: u32>(registers: &mut Registers) {
    // SAFETY: Every word of `WORDS` is a data-processing instruction that
    // writes only `V0`, `X0`, `NZCV` and `FPSR`. The block names the first
    // three as outputs, reads the inputs through valid pointers, does not touch
    // the stack and restores `FPCR` before Rust code uses it. The status bits
    // in `FPSR` have no meaning for Rust code.
    unsafe {
        asm!(
            "ldp q0, q1, [{v}]",
            "ldp q2, q3, [{v}, #32]",
            "mrs {saved}, fpcr",
            "msr nzcv, {nzcv}",
            "msr fpcr, {fpcr}",
            "msr fpsr, xzr",
            ".inst {word}",
            "mrs {fpsr}, fpsr",
            "msr fpcr, {saved}",
            "mrs {nzcv}, nzcv",
            "str q0, [{v}]",
            word = const WORD,
            v = in(reg) registers.v.as_mut_ptr(),
            saved = out(reg) _,
            nzcv = inout(reg) registers.nzcv,
            fpcr = in(reg) registers.fpcr,
            fpsr = out(reg) registers.fpsr,
            inout("x0") registers.x[0],
            in("x1") registers.x[1],
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            options(nostack),
        );
    }
}

/// An instruction word with the function that runs it.
type Instruction = (u32, fn(&mut Registers));

macro_rules! instructions {
    ($($word:expr),* $(,)?) => {
        [$(($word, execute::<{ $word }> as fn(&mut Registers))),*]
    };
}

/// The same instruction with half, single and double precision operands.
macro_rules! scalar_formats {
    ($($word:expr),* $(,)?) => {
        [$(instructions![$word | 3 << 22, $word, $word | 1 << 22]),*]
    };
}

/// The same instruction with two and four single and two double precision
/// lanes.
macro_rules! vector_formats {
    ($($word:expr),* $(,)?) => {
        [$(instructions![$word, $word | 1 << 30, $word | 1 << 30 | 1 << 22]),*]
    };
}

/// `V0 = V1 op V2` and `V0 = V1 * V2 +- V3`.
const ARITHMETIC: [[Instruction; 3]; 14] = scalar_formats![
    0x1e22_0820, // FMUL
    0x1e22_1820, // FDIV
    0x1e22_2820, // FADD
    0x1e22_3820, // FSUB
    0x1e22_4820, // FMAX
    0x1e22_5820, // FMIN
    0x1e22_6820, // FMAXNM
    0x1e22_7820, // FMINNM
    0x1e22_8820, // FNMUL
    0x1f02_0c20, // FMADD
    0x1f02_8c20, // FMSUB
    0x1f22_0c20, // FNMADD
    0x1f22_8c20, // FNMSUB
    0x1e22_1c20, // FCSEL NE
];

/// Operations of one operand, comparisons and conversions.
const UNARY: [[Instruction; 3]; 31] = scalar_formats![
    0x1e20_4020, // FMOV
    0x1e20_c020, // FABS
    0x1e21_4020, // FNEG
    0x1e21_c020, // FSQRT
    0x1e24_4020, // FRINTN
    0x1e24_c020, // FRINTP
    0x1e25_4020, // FRINTM
    0x1e25_c020, // FRINTZ
    0x1e26_4020, // FRINTA
    0x1e27_c020, // FRINTI
    0x1e22_2020, // FCMP
    0x1e20_2028, // FCMP with zero
    0x1e22_2030, // FCMPE
    0x1e20_2038, // FCMPE with zero
    0x1e20_0020, // FCVTNS to W
    0x1e21_0020, // FCVTNU to W
    0x9e20_0020, // FCVTNS to X
    0x9e21_0020, // FCVTNU to X
    0x1e24_0020, // FCVTAS to W
    0x9e25_0020, // FCVTAU to X
    0x1e28_0020, // FCVTPS to W
    0x9e29_0020, // FCVTPU to X
    0x1e30_0020, // FCVTMS to W
    0x9e31_0020, // FCVTMU to X
    0x1e38_0020, // FCVTZS to W
    0x1e39_0020, // FCVTZU to W
    0x9e38_0020, // FCVTZS to X
    0x9e39_0020, // FCVTZU to X
    0x1e22_0020, // SCVTF from W
    0x9e22_0020, // SCVTF from X
    0x9e23_0020, // UCVTF from X
];

/// Conversions between the formats.
const CONVERSIONS: [Instruction; 6] = instructions![
    0x1e22_c020, // FCVT D, S
    0x1e23_c020, // FCVT H, S
    0x1e62_4020, // FCVT S, D
    0x1e63_c020, // FCVT H, D
    0x1ee2_4020, // FCVT S, H
    0x1ee2_c020, // FCVT D, H
];

/// Operations on every lane. `FMLA` and `FMLS` accumulate into `V0`.
const VECTOR: [[Instruction; 3]; 13] = vector_formats![
    0x0e22_d420, // FADD
    0x0ea2_d420, // FSUB
    0x2e22_dc20, // FMUL
    0x2e22_fc20, // FDIV
    0x0e22_f420, // FMAX
    0x0ea2_f420, // FMIN
    0x0e22_c420, // FMAXNM
    0x0ea2_c420, // FMINNM
    0x0e22_cc20, // FMLA
    0x0ea2_cc20, // FMLS
    0x0ea0_f820, // FABS
    0x2ea0_f820, // FNEG
    0x2ea1_f820, // FSQRT
];

/// The largest and the smallest of four lanes.
const REDUCTIONS: [Instruction; 4] = instructions![
    0x6e30_f820, // FMAXV
    0x6eb0_f820, // FMINV
    0x6e30_c820, // FMAXNMV
    0x6eb0_c820, // FMINNMV
];

/// A xorshift generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        ((self.next() >> 32) as usize) % limit
    }

    /// A number of the format with `exponent_bits` and `fraction_bits`. Half of
    /// them are at a boundary of the format, the others are close to one, so
    /// that the operations round.
    fn number(&mut self, exponent_bits: u32, fraction_bits: u32) -> u64 {
        let sign = (self.next() >> 63) << (exponent_bits + fraction_bits);
        let fraction_mask = (1u64 << fraction_bits) - 1;
        let largest_exponent = (1u64 << exponent_bits) - 1;
        let bias = largest_exponent >> 1;
        let fraction = self.next() & fraction_mask;
        let (exponent, fraction) = match self.below(20) {
            0 => (0, 0),
            1 => (0, 1),
            2 => (0, fraction_mask),
            3 => (0, fraction),
            4 => (1, 0),
            5 => (1 + fraction % 4, fraction),
            6 => (largest_exponent - 1, fraction_mask),
            7 => (largest_exponent, 0),
            8 => (largest_exponent, fraction | 1 << (fraction_bits - 1)),
            9 => (largest_exponent, (fraction >> 1) | 1),
            // Around the limits of the integers.
            10 => (bias + 30 + fraction % 4, fraction).min((largest_exponent - 1, fraction)),
            11 => (bias + 62 + fraction % 4, fraction).min((largest_exponent - 1, fraction)),
            12 => (bias, 0),
            // Halves, which are ties for conversions to integers.
            13 => (bias + 1, fraction & (3 << (fraction_bits - 2))),
            14 => (bias - 1, 0),
            _ => (bias - 3 + self.next() % 6, fraction),
        };
        sign | exponent << fraction_bits | fraction
    }

    /// A V register whose lanes have the format with `bits`.
    fn vector(&mut self, bits: u32) -> [u64; 2] {
        let mut lanes = [0u64; 2];
        for (index, half) in lanes.iter_mut().enumerate() {
            for lane in 0..64 / bits {
                let number = match bits {
                    16 => self.number(5, 10),
                    32 => self.number(8, 23),
                    _ => self.number(11, 52),
                };
                *half |= number << (lane * bits);
            }
            // The bits above a scalar operand are ignored.
            if index == 1 && self.below(4) == 0 {
                *half = self.next();
            }
        }
        lanes
    }

    /// A rounding mode with any of `FZ16`, `FZ`, `DN` and `AHP`.
    fn control(&mut self) -> u64 {
        const FLAGS: [u32; 6] = [19, 22, 23, 24, 25, 26];
        let choice = self.next();
        FLAGS
            .iter()
            .enumerate()
            .filter(|(index, _)| choice >> (8 * index) & 3 == 0)
            .fold(0, |control, (_, bit)| control | 1 << bit)
    }

    /// `bits` is the width of the operands.
    fn registers(&mut self, bits: u32) -> Registers {
        let integer = self.next() >> self.below(64);
        Registers {
            v: [(); 4].map(|()| self.vector(bits)),
            x: [
                self.next(),
                if self.below(2) == 0 {
                    integer
                } else {
                    integer.wrapping_neg()
                },
            ],
            nzcv: (self.next() >> 60) << 28,
            fpcr: self.control(),
            fpsr: 0,
        }
    }
}

/// Runs the operations of a lifted instruction.
fn interpret(ops: &[SmirOp], registers: &mut Registers) {
    let mut ctx = SmirContext::new_aarch64();
    let mut memory = FlatMemory::new(1);
    let ArchRegState::Aarch64(state) = &mut ctx.arch_regs else {
        unreachable!()
    };
    state.v[..4].copy_from_slice(&registers.v);
    state.fpcr = registers.fpcr as u32;
    for (number, value) in registers.x.into_iter().enumerate() {
        ctx.write_vreg(VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))), value);
    }
    let flags = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
    ctx.write_vreg(flags, registers.nzcv);
    let interpreter = SmirInterpreter::new();
    for op in ops {
        interpreter
            .execute_op(&mut ctx, &mut memory, op)
            .expect("no memory access");
    }
    assert!(ctx.exit_reason.is_none(), "{:?}", ctx.exit_reason);
    registers.nzcv = ctx.read_vreg(flags);
    registers.x[0] = ctx.read_vreg(VReg::Arch(ArchReg::Arm(ArmReg::X(0))));
    let ArchRegState::Aarch64(state) = &ctx.arch_regs else {
        unreachable!()
    };
    registers.v[0] = state.v[0];
    registers.fpsr = u64::from(state.fpsr);
}

/// The operation of a conversion between `X1` or `V1` and `V0` or `X0`, which
/// the lifter does not translate.
fn integer_conversion(word: u32) -> Option<OpKind> {
    if word & 0x7f20_fc00 != 0x1e20_0000 {
        return None;
    }
    let int_width = if word >> 31 == 0 {
        OpWidth::W32
    } else {
        OpWidth::W64
    };
    let fp_precision = match (word >> 22) & 3 {
        0 => FpPrecision::F32,
        1 => FpPrecision::F64,
        _ => FpPrecision::F16,
    };
    let round = match (word >> 19) & 3 {
        0 => FpRoundMode::RoundNearest,
        1 => FpRoundMode::RoundUp,
        2 => FpRoundMode::RoundDown,
        _ => FpRoundMode::RoundTowardZero,
    };
    let signed = word & 1 << 16 == 0;
    let [x0, x1] = [0, 1].map(|number| VReg::Arch(ArchReg::Arm(ArmReg::X(number))));
    let [v0, v1] = [0, 1].map(|number| VReg::Arch(ArchReg::Arm(ArmReg::V(number))));
    let to_integer = |round| OpKind::FpToInt {
        dst: x0,
        src: v1,
        fp_precision,
        int_width,
        signed,
        round,
    };
    match (word >> 17) & 3 {
        0 => Some(to_integer(round)),
        1 => Some(OpKind::IntToFp {
            dst: v0,
            src: x1,
            int_width,
            fp_precision,
            signed,
        }),
        2 => Some(to_integer(FpRoundMode::RoundNearestTiesAway)),
        _ => None,
    }
}

/// Operations of `word`, unless the lifter leaves it to another interpreter.
fn lift(word: u32) -> Option<Vec<SmirOp>> {
    if let Some(kind) = integer_conversion(word) {
        return Some(vec![SmirOp::new(OpId(0), 0x1000, kind)]);
    }
    let mut context = LiftContext::new(SourceArch::Aarch64);
    let lifted = Aarch64Lifter::strict()
        .lift_insn(0x1000, &word.to_le_bytes(), &mut context)
        .ok()?;
    let continues = matches!(
        lifted.control_flow,
        ControlFlow::Fallthrough | ControlFlow::NextInsn
    );
    (continues && !lifted.ops.is_empty()).then_some(lifted.ops)
}

/// Compares the instructions and returns how many of them the lifter accepts.
fn compare(instructions: &[Instruction], bits: u32) -> usize {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut lifted = 0;
    let mut failures = Vec::new();
    for &(word, execute) in instructions {
        let Some(ops) = lift(word) else {
            continue;
        };
        lifted += 1;
        for _ in 0..CASES {
            let input = random.registers(bits);
            let mut expected = input;
            execute(&mut expected);
            let mut actual = input;
            interpret(&ops, &mut actual);
            if expected != actual {
                failures.push(format!(
                    "{word:#010x} {:?}\n  input    {input:x?}\n  host     {expected:x?}\n  lifted   {actual:x?}",
                    ops.iter().map(|op| &op.kind).collect::<Vec<_>>(),
                ));
                break;
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {lifted} instructions differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    lifted
}

/// The width of the operands in each column of a table.
fn column<const N: usize>(table: &[[Instruction; 3]; N], index: usize) -> Vec<Instruction> {
    table.iter().map(|formats| formats[index]).collect()
}

#[test]
fn scalar_instructions_match_the_host() {
    for (index, bits) in [16, 32, 64].into_iter().enumerate() {
        if bits == 16 && !std::arch::is_aarch64_feature_detected!("fp16") {
            println!("skipped: the host has no half-precision arithmetic");
            continue;
        }
        let lifted =
            compare(&column(&ARITHMETIC, index), bits) + compare(&column(&UNARY, index), bits);
        // The lifter does not translate FMAX and FMIN.
        let expected = ARITHMETIC.len() + UNARY.len() - 2;
        assert!(lifted >= expected, "{lifted} instructions with {bits} bits");
    }
}

#[test]
fn conversions_match_the_host() {
    for bits in [16, 32, 64] {
        assert_eq!(compare(&CONVERSIONS, bits), CONVERSIONS.len());
    }
}

#[test]
fn vector_instructions_match_the_host() {
    for (index, bits) in [32, 32, 64].into_iter().enumerate() {
        let lifted = compare(&column(&VECTOR, index), bits);
        assert!(lifted >= 13, "{lifted} instructions of arrangement {index}");
    }
    assert_eq!(compare(&REDUCTIONS, 32), 4);
}
