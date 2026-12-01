//! Standalone lowering and mem_helpers fail-closed tests for exact x86 binary FP ops.

use super::*;
use crate::smir::ir::types::{FpRoundMode, VecElementType, X86FpBinaryOp};

#[test]
fn lowerer_emits_standalone_x86_fp_binary_and_rejects_under_mem_helpers() {
    let xmm0 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
    let xmm1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    let xmm2 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)));

    // Standalone VDIVSS xmm0, xmm1, xmm2 -> VEX.LIG.F3.0F.WIG 5E /r
    let div_bytes = lower_single_op(OpKind::X86FpBinary {
        dst: xmm0,
        src1: xmm1,
        src2: xmm2,
        mask: None,
        elem: VecElementType::F32,
        lanes: 1,
        op: X86FpBinaryOp::Div,
        round: FpRoundMode::Dynamic,
        suppress_exceptions: false,
    });
    assert!(
        div_bytes.windows(4).any(|w| w == [0xC5, 0xF2, 0x5E, 0xC2]),
        "missing VDIVSS: {div_bytes:02X?}"
    );

    // Standalone EVEX VADDSD xmm0, xmm1, xmm2, {rd-sae} -> [62 f1 f7 38 58 c2]
    let add_er = lower_single_op(OpKind::X86FpBinary {
        dst: xmm0,
        src1: xmm1,
        src2: xmm2,
        mask: None,
        elem: VecElementType::F64,
        lanes: 1,
        op: X86FpBinaryOp::Add,
        round: FpRoundMode::RoundDown,
        suppress_exceptions: true,
    });
    assert!(
        add_er
            .windows(6)
            .any(|w| w == [0x62, 0xF1, 0xF7, 0x38, 0x58, 0xC2]),
        "missing EVEX VADDSD {{rd-sae}}: {add_er:02X?}"
    );

    // Under mem_helpers, un-provenanced X86FpBinary still fails closed.
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    b.push_op(
        0x1000,
        OpKind::X86FpBinary {
            dst: xmm0,
            src1: xmm1,
            src2: xmm2,
            mask: None,
            elem: VecElementType::F32,
            lanes: 1,
            op: X86FpBinaryOp::Div,
            round: FpRoundMode::Dynamic,
            suppress_exceptions: false,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    assert!(matches!(
        lowerer.lower_function(&b.finish()),
        Err(LowerError::UnsupportedOp { .. })
    ));
}
