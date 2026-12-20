//! Unit tests for `Aarch64X86_64Lowerer`.

use super::Aarch64X86_64Lowerer;
use crate::ir::ops::OpKind;
use crate::ir::types::{
    Address, ArchReg, ArmReg, AtomicOp, BlockId, FunctionId, MemWidth, MemoryOrder, VReg, VirtualId,
};
use crate::ir::{FunctionBuilder, Terminator};
use crate::lower::{LowerError, SmirLowerer};

fn x(n: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(n)))
}

fn lower_single_op_unsupported(kind: OpKind) -> String {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x2fa0);
    b.push_op(0x2fa0, kind);
    b.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = Aarch64X86_64Lowerer::new();
    match lowerer.lower_function(&b.finish()) {
        Err(LowerError::UnsupportedOp { op }) => op,
        Err(err) => panic!("unexpected lower error: {err:?}"),
        Ok(_) => panic!("operation lowered but should require atomic helper support"),
    }
}

#[test]
fn atomic_rmw_requires_atomic_memory_helper() {
    let op = lower_single_op_unsupported(OpKind::AtomicRmw {
        dst: x(0),
        addr: Address::Direct(x(1)),
        src: x(2),
        op: AtomicOp::Swap,
        width: MemWidth::B8,
        order: MemoryOrder::AcqRel,
    });

    assert!(
        op.contains("AtomicRmw") && op.contains("atomic memory helper"),
        "unexpected unsupported op: {op}"
    );
}

#[test]
fn cas_requires_atomic_compare_exchange_helper() {
    let op = lower_single_op_unsupported(OpKind::Cas {
        dst: x(2),
        success: x(3),
        addr: Address::Direct(x(1)),
        expected: x(2),
        new_val: x(0),
        width: MemWidth::B8,
        order: MemoryOrder::AcqRel,
    });

    assert!(
        op.contains("CAS") && op.contains("atomic compare-and-swap helper"),
        "unexpected unsupported op: {op}"
    );
}

#[test]
fn store_exclusive_translates_helper_ok_to_status() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x2fa0);
    b.push_op(
        0x2fa0,
        OpKind::StoreExclusive {
            status: x(2),
            src: x(0),
            addr: Address::Direct(x(1)),
            width: MemWidth::B4,
            order: MemoryOrder::Relaxed,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer
        .lower_function(&b.finish())
        .expect("lower store-exclusive");
    let code = lowerer.finalize().expect("finalize");

    // test rax, rax; sete al; movzx rax, al
    let helper_ok_to_status = [0x48, 0x85, 0xc0, 0x0f, 0x94, 0xc0, 0x48, 0x0f, 0xb6, 0xc0];
    assert!(
        code.windows(helper_ok_to_status.len())
            .any(|window| window == helper_ok_to_status),
        "missing helper-ok to STXR-status conversion in generated code: {code:02x?}"
    );
}

#[test]
fn rejects_phi_nodes_and_locals() {
    use crate::ir::types::LocalId;
    use crate::ir::{LocalSlot, PhiNode};

    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    b.push_op(0x1000, OpKind::Nop);
    b.set_terminator(Terminator::Return { values: vec![] });
    let mut func = b.finish();
    func.locals.push(LocalSlot {
        id: LocalId(0),
        size: 8,
        align: 8,
    });
    assert!(Aarch64X86_64Lowerer::new().lower_function(&func).is_err());

    func.locals.clear();
    func.blocks[0].phis.push(PhiNode {
        dst: VReg::Virtual(VirtualId(0)),
        sources: vec![(BlockId(0), x(0))],
    });
    assert!(Aarch64X86_64Lowerer::new().lower_function(&func).is_err());
}
