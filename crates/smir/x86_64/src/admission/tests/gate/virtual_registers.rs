//! Admission of blocks by whether they materialize a virtual register.

use super::*;
use rax_smir::ir::TrapKind;

#[test]
fn clobber_gate_passes_pure_arch_block() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    b.push_op(
        0x1000,
        OpKind::Add {
            dst: x86(X86Reg::Rax),
            src1: x86(X86Reg::Rax),
            src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });
    assert!(is_native_clobber_safe(&b.finish()));
}

#[test]
fn clobber_gate_rejects_virtual_temp() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    let tmp = b.alloc_vreg(); // VReg::Virtual
    b.push_op(
        0x1000,
        OpKind::Add {
            dst: tmp, // writes a virtual temporary -> would clobber a guest GPR
            src1: x86(X86Reg::Rax),
            src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });
    assert!(!is_native_clobber_safe(&b.finish()));
}

#[test]
fn clobber_gate_excludes_exit_blocks() {
    // entry: add rax,rcx (arch) → Branch to exit_blk
    // exit_blk: writes a VIRTUAL temp, then Trap (a frontier the JIT skips).
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    let exit_blk = b.create_block(0x2000);
    b.push_op(
        0x1000,
        OpKind::Add {
            dst: x86(X86Reg::Rax),
            src1: x86(X86Reg::Rax),
            src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    b.set_terminator(Terminator::Branch { target: exit_blk });
    b.switch_to_block(exit_blk);
    let tmp = b.alloc_vreg();
    b.push_op(
        0x2000,
        OpKind::Add {
            dst: tmp, // virtual temp — only safe because this block is skipped
            src1: x86(X86Reg::Rax),
            src2: SrcOperand::Reg(x86(X86Reg::Rcx)),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    b.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let func = b.finish();

    assert!(
        !is_native_clobber_safe(&func),
        "exit block's virtual write trips the strict gate"
    );
    let mut exits = std::collections::HashMap::new();
    exits.insert(exit_blk, 0x2000u64);
    assert!(
        is_native_clobber_safe_excluding(&func, &exits, false),
        "excluding the (skipped) exit block, the executed region is safe"
    );
}

#[test]
fn clobber_gate_exempts_folded_testcondition() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    let t_blk = b.create_block(0x2000);
    let f_blk = b.create_block(0x3000);
    let cond = b.alloc_vreg();
    b.push_op(
        0x1000,
        OpKind::Sub {
            dst: x86(X86Reg::Rcx),
            src1: x86(X86Reg::Rcx),
            src2: SrcOperand::imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::All,
        },
    );
    // Trailing TestCondition feeding the CondBranch: lowerer folds it, never
    // materializing `cond`, so the gate must treat the block as safe.
    b.push_op(
        0x1003,
        OpKind::TestCondition {
            dst: cond,
            cond: Condition::Ne,
        },
    );
    b.set_terminator(Terminator::CondBranch {
        cond,
        true_target: t_blk,
        false_target: f_blk,
    });
    b.switch_to_block(t_blk);
    b.set_terminator(Terminator::Return { values: vec![] });
    b.switch_to_block(f_blk);
    b.set_terminator(Terminator::Return { values: vec![] });
    assert!(is_native_clobber_safe(&b.finish()));
}
