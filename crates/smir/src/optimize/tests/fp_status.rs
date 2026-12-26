//! Arm floating-point operations whose results are dead still accumulate the
//! exception bits of `FPSR`.

use super::*;
use crate::ir::types::{FpPrecision, SourceArch};
use crate::lift::arm::aarch64::Aarch64Lifter;
use crate::lift::{LiftContext, SmirLifter};

/// Instructions that can set a cumulative bit of `FPSR` and that have SMIR
/// operations. The encodings are from LLVM MC.
const STATUS: [(&str, u32); 22] = [
    ("fcmp s0, s1", 0x1e21_2000),
    ("fcmpe d0, #0.0", 0x1e60_2018),
    ("fadd s2, s0, s1", 0x1e21_2802),
    ("fsub d2, d0, d1", 0x1e61_3802),
    ("fmul h2, h0, h1", 0x1ee1_0802),
    ("fnmul s2, s0, s1", 0x1e21_8802),
    ("fdiv s2, s0, s1", 0x1e21_1802),
    ("fsqrt d2, d0", 0x1e61_c002),
    ("fmadd d2, d0, d1, d3", 0x1f41_0c02),
    ("fnmsub s2, s0, s1, s3", 0x1f21_8c02),
    ("fminnm d2, d0, d1", 0x1e61_7802),
    ("fcvt d2, s0", 0x1e22_c002),
    ("fcvt s2, d0", 0x1e62_4002),
    ("frinti s2, s0", 0x1e27_c002),
    ("fadd v2.4s, v0.4s, v1.4s", 0x4e21_d402),
    ("fsub v2.2d, v0.2d, v1.2d", 0x4ee1_d402),
    ("fmul v2.4s, v0.4s, v1.4s", 0x6e21_dc02),
    ("fdiv v2.2d, v0.2d, v1.2d", 0x6e61_fc02),
    ("fsqrt v2.4s, v0.4s", 0x6ea1_f802),
    ("fmax v2.4s, v0.4s, v1.4s", 0x4e21_f402),
    ("fminnm v2.4s, v0.4s, v1.4s", 0x4ea1_c402),
    ("fmaxnmv s2, v0.4s", 0x6e30_c802),
];

/// Instructions that only move bits or work on integers.
const EXACT: [(&str, u32); 6] = [
    ("fmov d2, d3", 0x1e60_4062),
    ("fabs s2, s0", 0x1e20_c002),
    ("fneg s2, s0", 0x1e21_4002),
    ("add v2.4s, v0.4s, v1.4s", 0x4ea1_8402),
    ("smax v2.4s, v0.4s, v1.4s", 0x4ea1_6402),
    ("addv s2, v0.4s", 0x4eb1_b802),
];

fn has_status_effect(name: &str, word: u32) -> bool {
    let mut context = LiftContext::new(SourceArch::Aarch64);
    let lifted = Aarch64Lifter::new()
        .lift_insn(0x1000, &word.to_le_bytes(), &mut context)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    assert!(!lifted.ops.is_empty(), "{name} has no operations");
    lifted.ops.iter().any(|op| op.kind.has_side_effects())
}

#[test]
fn lifted_operations_name_their_status_effects() {
    for (name, word) in STATUS {
        assert!(has_status_effect(name, word), "{name}");
    }
    for (name, word) in EXACT {
        assert!(!has_status_effect(name, word), "{name}");
    }
}

#[test]
fn unread_conversions_to_an_integer_stay() {
    let x = |number| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
    for level in [OptLevel::O1, OptLevel::O2] {
        let conversion = OpKind::FpToInt {
            dst: x(2),
            src: VReg::Arch(ArchReg::Arm(ArmReg::V(0))),
            fp_precision: FpPrecision::F64,
            int_width: OpWidth::W64,
            signed: true,
            round: FpRoundMode::RoundTowardZero,
        };
        let overwrite = OpKind::Mov {
            dst: x(2),
            src: SrcOperand::Imm(0),
            width: OpWidth::W64,
        };
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(0x1000, conversion.clone());
        builder.push_op(0x1004, overwrite.clone());
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut function = builder.finish();
        optimize_function(&mut function, level);
        let kinds: Vec<_> = function.blocks[0].ops.iter().map(|op| &op.kind).collect();
        assert_eq!(
            format!("{kinds:?}"),
            format!("{:?}", [&conversion, &overwrite]),
            "{level:?}"
        );
    }
}
