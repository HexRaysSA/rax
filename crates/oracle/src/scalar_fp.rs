//! JSON serialization for scalar floating-point arithmetic and comparison.

use super::{OracleJson, Value, json};
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{FpPrecision, VReg};

pub(super) fn operation_json(operation: &OpKind) -> Value {
    match operation {
        OpKind::FAdd {
            dst,
            src1,
            src2,
            precision,
        } => two_source_json("fadd", dst, src1, src2, precision),
        OpKind::FSub {
            dst,
            src1,
            src2,
            precision,
        } => two_source_json("fsub", dst, src1, src2, precision),
        OpKind::FMul {
            dst,
            src1,
            src2,
            precision,
        } => two_source_json("fmul", dst, src1, src2, precision),
        OpKind::FDiv {
            dst,
            src1,
            src2,
            precision,
        } => two_source_json("fdiv", dst, src1, src2, precision),
        OpKind::FMin {
            dst,
            src1,
            src2,
            precision,
        } => two_source_json("fmin", dst, src1, src2, precision),
        OpKind::FMax {
            dst,
            src1,
            src2,
            precision,
        } => two_source_json("fmax", dst, src1, src2, precision),
        OpKind::FCmp {
            src1,
            src2,
            precision,
            signaling,
        } => json!({
            "opcode": "fcmp",
            "src1": src1.oracle_json(),
            "src2": src2.oracle_json(),
            "precision": precision.oracle_json(),
            "signaling": signaling,
        }),
        _ => json!({ "opcode": "invalid_scalar_fp" }),
    }
}

fn two_source_json(
    opcode: &str,
    dst: &VReg,
    src1: &VReg,
    src2: &VReg,
    precision: &FpPrecision,
) -> Value {
    json!({
        "opcode": opcode,
        "dst": dst.oracle_json(),
        "src1": src1.oracle_json(),
        "src2": src2.oracle_json(),
        "precision": precision.oracle_json(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smir_op_kind_json;

    #[test]
    fn every_operation_reports_its_opcode_and_operands() {
        let [dst, src1, src2] = [1, 2, 3].map(VReg::virt);
        let precision = FpPrecision::F64;
        macro_rules! check {
            ($($variant:ident => $opcode:literal),* $(,)?) => {
                $(
                    let operation = OpKind::$variant {
                        dst,
                        src1,
                        src2,
                        precision,
                    };
                    let expected = json!({
                        "opcode": $opcode,
                        "dst": dst.oracle_json(),
                        "src1": src1.oracle_json(),
                        "src2": src2.oracle_json(),
                        "precision": precision.oracle_json(),
                    });
                    assert_eq!(smir_op_kind_json(&operation), expected);
                )*
            };
        }
        check!(
            FAdd => "fadd",
            FSub => "fsub",
            FMul => "fmul",
            FDiv => "fdiv",
            FMin => "fmin",
            FMax => "fmax",
        );
        for signaling in [false, true] {
            let operation = OpKind::FCmp {
                src1,
                src2,
                precision,
                signaling,
            };
            let expected = json!({
                "opcode": "fcmp",
                "src1": src1.oracle_json(),
                "src2": src2.oracle_json(),
                "precision": precision.oracle_json(),
                "signaling": signaling,
            });
            assert_eq!(smir_op_kind_json(&operation), expected);
        }
    }
}
