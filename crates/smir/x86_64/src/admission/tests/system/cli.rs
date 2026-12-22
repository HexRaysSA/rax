//! Fail-closed native admission and ABI-layout coverage for x86 CLI.

use super::*;
use crate::admission::GuestRegs;
use crate::lower::x86_cli_shape_valid;
use crate::{
    X86_GUEST_CLI_FN_OFFSET, X86_GUEST_FAR_RETURN_FN_OFFSET, X86_GUEST_INTERRUPT_FLAGS_OFFSET,
};

fn cli(requires_apx: bool, next_pc: u64) -> OpKind {
    OpKind::X86Cli {
        requires_apx,
        next_pc,
    }
}

fn smir_op(pc: u64, kind: OpKind) -> rax_smir::ir::ops::SmirOp {
    rax_smir::ir::ops::SmirOp::new(rax_smir::ir::types::OpId(0), pc, kind)
}

#[test]
fn x86_cli_state_layout_is_exact_appended_and_zero_initialized() {
    assert_eq!(
        std::mem::offset_of!(GuestRegs, interrupt_flags),
        X86_GUEST_INTERRUPT_FLAGS_OFFSET as usize
    );
    assert_eq!(
        X86_GUEST_INTERRUPT_FLAGS_OFFSET,
        X86_GUEST_FAR_RETURN_FN_OFFSET + 8
    );
    assert_eq!(
        std::mem::offset_of!(GuestRegs, cli_fn),
        X86_GUEST_CLI_FN_OFFSET as usize
    );
    assert_eq!(
        X86_GUEST_CLI_FN_OFFSET,
        X86_GUEST_INTERRUPT_FLAGS_OFFSET + 8
    );
    assert_eq!(GuestRegs::default().interrupt_flags, 0);
    assert_eq!(GuestRegs::default().cli_fn, 0);
}

#[test]
fn x86_gate_admits_every_exact_cli_length_and_apx_form() {
    for (requires_apx, lengths) in [(false, &[1_u64, 2, 15][..]), (true, &[3, 4, 15])] {
        for &length in lengths {
            let kind = cli(requires_apx, 0x1000 + length);
            let op = smir_op(0x1000, kind.clone());
            assert!(kind.is_jit_safe(), "APX={requires_apx} len={length}");
            assert!(x86_cli_shape_valid(&op), "APX={requires_apx} len={length}");
            assert!(x86_gate(kind), "APX={requires_apx} len={length}");
        }
    }
}

#[test]
fn x86_cli_gate_rejects_malformed_frontiers_hints_and_cross_hosts() {
    for malformed in [
        cli(false, 0x1000),
        cli(false, 0x1010),
        cli(false, 0x0FFF),
        cli(true, 0x1002),
        cli(true, 0x1010),
    ] {
        assert!(malformed.is_jit_safe(), "class whitelist is shape-agnostic");
        assert!(!x86_cli_shape_valid(&smir_op(0x1000, malformed.clone())));
        assert!(!x86_gate(malformed));
    }

    let exact = cli(false, 0x1001);
    assert!(!aarch64_gate(vec![exact.clone()], false));
    assert!(!x86_aarch64_gate(vec![exact.clone()]));
    assert!(!x86_aarch64_scalar_shape_valid(&exact));

    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    builder.push_op(0x1000, exact);
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut hinted = builder.finish();
    hinted.blocks[0].ops[0].x86_hint = Some(X86OpHint::RexByteReg);
    assert!(!x86_cli_shape_valid(&hinted.blocks[0].ops[0]));
    assert!(!is_native_clobber_safe(&hinted));
}

#[test]
fn x86_cli_survives_o2_and_remains_admitted() {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    builder.push_op(0x1000, cli(true, 0x1003));
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut function = builder.finish();
    rax_smir::optimize::optimize_function(&mut function, rax_smir::optimize::OptLevel::O2);

    assert!(matches!(
        function.entry_block().unwrap().ops.as_slice(),
        [rax_smir::ir::ops::SmirOp {
            kind: OpKind::X86Cli {
                requires_apx: true,
                next_pc: 0x1003
            },
            ..
        }]
    ));
    assert!(is_native_clobber_safe(&function));
}
