//! `FCMP` and `FCMPE` results in `NZCV` and `FPSR`.

use super::*;
use rax_smir::ir::types::FpPrecision;

const INVALID: u32 = 1;

fn v(number: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(number)))
}

fn x(number: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
}

/// `NZCV`, bit 0 of `FPSR` and whether `LT` and `VS` hold after a comparison
/// that follows an instruction with other flags.
fn compare(
    first: u64,
    second: u64,
    precision: FpPrecision,
    signaling: bool,
) -> (u64, u32, [bool; 2]) {
    let mut ctx = SmirContext::new_aarch64();
    let mut memory = FlatMemory::new(1);
    ctx.write_vreg(v(0), first);
    ctx.write_vreg(v(1), second);
    let ops = [
        // ANDS xzr, xzr, #1 leaves pending flags with Z set.
        OpKind::And {
            dst: x(0),
            src1: VReg::Imm(0),
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
        OpKind::FCmp {
            src1: v(0),
            src2: v(1),
            precision,
            signaling,
        },
        OpKind::Mov {
            dst: x(1),
            src: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::Nzcv))),
            width: OpWidth::W64,
        },
        OpKind::TestCondition {
            dst: x(2),
            cond: Condition::Slt,
        },
        OpKind::TestCondition {
            dst: x(3),
            cond: Condition::Overflow,
        },
    ];
    let interpreter = SmirInterpreter::new();
    for (index, kind) in ops.into_iter().enumerate() {
        let op = SmirOp::new(OpId(index as u16), 0x1000, kind);
        interpreter
            .execute_op(&mut ctx, &mut memory, &op)
            .expect("no memory access");
    }
    let ArchRegState::Aarch64(registers) = &ctx.arch_regs else {
        unreachable!()
    };
    let status = registers.fpsr & INVALID;
    let conditions = [x(2), x(3)].map(|register| ctx.read_vreg(register) != 0);
    (ctx.read_vreg(x(1)), status, conditions)
}

#[test]
fn comparisons_set_the_flags_of_the_architecture() {
    // One, two, infinity, a quiet NaN, a signaling NaN and negative zero.
    let formats = [
        (
            FpPrecision::F16,
            [0x3c00, 0x4000, 0x7c00, 0x7e00, 0x7d00, 0x8000],
        ),
        (
            FpPrecision::F32,
            [
                0x3f80_0000,
                0x4000_0000,
                0x7f80_0000,
                0x7fc0_0000,
                0x7fa0_0000,
                0x8000_0000,
            ],
        ),
        (
            FpPrecision::F64,
            [
                0x3ff0_0000_0000_0000,
                0x4000_0000_0000_0000,
                0x7ff0_0000_0000_0000,
                0x7ff8_0000_0000_0000,
                0x7ff4_0000_0000_0000,
                0x8000_0000_0000_0000,
            ],
        ),
    ];
    for (precision, [one, two, infinity, quiet, signaling, negative_zero]) in formats {
        // FPCompare of the Arm ARM: NZCV is 0b0110 for equal, 0b1000 for less,
        // 0b0010 for greater and 0b0011 for unordered operands.
        let cases = [
            (one, one, 0x6000_0000, 0, [false, false]),
            (0, negative_zero, 0x6000_0000, 0, [false, false]),
            (one, two, 0x8000_0000, 0, [true, false]),
            (two, one, 0x2000_0000, 0, [false, false]),
            (two, infinity, 0x8000_0000, 0, [true, false]),
            (one, quiet, 0x3000_0000, 0, [true, true]),
            (quiet, quiet, 0x3000_0000, 0, [true, true]),
            (signaling, one, 0x3000_0000, INVALID, [true, true]),
        ];
        for (first, second, nzcv, status, conditions) in cases {
            assert_eq!(
                compare(first, second, precision, false),
                (nzcv, status, conditions),
                "FCMP {first:#x}, {second:#x} {precision:?}"
            );
            let is_unordered = nzcv == 0x3000_0000;
            assert_eq!(
                compare(first, second, precision, true),
                (nzcv, u32::from(is_unordered), conditions),
                "FCMPE {first:#x}, {second:#x} {precision:?}"
            );
        }
    }
}
