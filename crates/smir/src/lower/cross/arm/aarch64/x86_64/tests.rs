//! Unit tests for `Aarch64X86_64Lowerer`.

use std::collections::HashMap;

use super::homes::StateWord;
use super::{Aarch64X86_64Lowerer, RHS, STATE};
use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::{OpKind, X86AluEncoding};
use crate::ir::types::{
    Address, ArchReg, ArmReg, AtomicOp, BlockId, DispSize, FunctionId, MemWidth, MemoryOrder,
    OpWidth, SignExtend, VReg, VirtualId,
};
use crate::ir::{FunctionBuilder, Terminator};
use crate::lower::aarch64::A64LinkedRegion;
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

/// Lower a loop of the instruction `kind` that ends when X1 is zero.
fn lower_loop(kind: OpKind, linked: bool) -> Aarch64X86_64Lowerer {
    lower_loop_with(kind, linked, |_| {})
}

fn lower_loop_with(
    kind: OpKind,
    linked: bool,
    configure: impl FnOnce(&mut Aarch64X86_64Lowerer),
) -> Aarch64X86_64Lowerer {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    let head = b.current_block();
    let after = b.create_block(0x1004);
    b.push_op(0x1000, kind);
    b.set_terminator(Terminator::CondBranch {
        cond: x(1),
        true_target: head,
        false_target: after,
    });
    b.switch_to_block(after);
    b.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_hot_gpr_cache(true);
    lowerer.set_fast_tlb(true);
    configure(&mut lowerer);
    if linked {
        lowerer.set_linked_region(A64LinkedRegion::default());
    }
    lowerer.set_native_exit_edges(HashMap::from([((head, head), 0x1000)]));
    lowerer.set_budgeted_native_exit_edges(true);
    lowerer.set_block_insn_counts(HashMap::from([(head, 1)]));
    lowerer.lower_function(&b.finish()).unwrap();
    lowerer
}

/// How often the code uses the word at `offset` of the guest state.
fn accesses(lowerer: &Aarch64X86_64Lowerer, offset: i32) -> usize {
    let offset = offset.to_le_bytes();
    let code = lowerer.code.data();
    code.windows(4).filter(|bytes| *bytes == offset).count()
}

#[test]
fn a_loop_keeps_the_retirement_count_in_a_register() {
    let lowerer = lower_loop(OpKind::Nop, true);
    assert!(lowerer.homes.word(StateWord::RetiredCount).is_some());
    // The count is only in the guest state for the check at the entry, the load
    // after it, the store at the exit, and three times where the limit rises.
    assert_eq!(
        accesses(&lowerer, Aarch64GuestRegs::RETIRED_COUNT_OFFSET),
        6
    );

    // The other tiers read the count while the code runs.
    let lowerer = lower_loop(OpKind::Nop, false);
    assert!(lowerer.homes.word(StateWord::RetiredCount).is_none());
}

/// A pass compares its count with the limit and has one more jump. The budget and
/// the request are read where the limit rises.
#[test]
fn a_loop_edge_makes_one_comparison() {
    let lowerer = lower_loop(OpKind::Nop, true);
    let mut expected = Aarch64X86_64Lowerer::new();
    let comparison = 0x38; // the 8-bit form of CMP
    expected.asm().emit_alu_mem_disp(
        comparison,
        RHS,
        STATE,
        Aarch64GuestRegs::RETIREMENT_LIMIT_OFFSET,
        DispSize::Auto,
        OpWidth::W64,
        X86AluEncoding::RegRm,
    );
    expected.code.emit_bytes(&[0x0F, 0x8E]); // JLE rel32
    let expected = expected.code.data();
    let code = lowerer.code.data();
    let found = code
        .windows(expected.len())
        .filter(|bytes| *bytes == expected);
    assert_eq!(found.count(), 1, "{code:x?}");

    for slot in [
        Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET,
        Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET,
    ] {
        assert_eq!(accesses(&lowerer, slot), 1);
    }
}

/// Behind a block of `request_checks`, the next check looks for a request.
#[test]
fn a_block_can_ask_for_a_look_at_the_requests() {
    let limits = |request_checks: &[BlockId]| {
        let region = A64LinkedRegion {
            request_checks: request_checks.iter().copied().collect(),
            ..Default::default()
        };
        let lowerer = lower_loop_with(OpKind::Nop, false, |lowerer| {
            lowerer.set_linked_region(region);
        });
        accesses(&lowerer, Aarch64GuestRegs::RETIREMENT_LIMIT_OFFSET)
    };
    // The entry and the edge read the limit, and the code that raises it writes it.
    assert_eq!(limits(&[]), 3);
    assert_eq!(limits(&[BlockId(0)]), 4);
}

#[test]
fn a_loop_keeps_the_pointer_to_the_table_of_its_loads_in_a_register() {
    // A guard in front of the loop cannot translate an address from memory.
    let load = OpKind::Load {
        dst: x(3),
        addr: Address::Direct(x(3)),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let lowerer = lower_loop(load, true);
    assert!(lowerer.homes.word(StateWord::ReadTable).is_some());
    assert!(lowerer.homes.word(StateWord::WriteTable).is_none());
    // The entry and the code behind the helper call for a miss load the pointer.
    let pointer = Aarch64GuestRegs::READ_TLB_PTR_OFFSET;
    assert!((1..=2).contains(&accesses(&lowerer, pointer)));

    let lowerer = lower_loop(OpKind::Nop, true);
    assert!(lowerer.homes.word(StateWord::ReadTable).is_none());
}

#[test]
fn only_accesses_that_compare_their_page_count_its_changes() {
    let load = |scattered: &[u64]| {
        let kind = OpKind::Load {
            dst: x(3),
            addr: Address::Direct(x(3)),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        };
        lower_loop_with(kind, true, |lowerer| {
            lowerer.set_recent_pages(true);
            lowerer.set_scattered_accesses(scattered.iter().copied().collect());
        })
    };
    let slots = [
        Aarch64GuestRegs::PAGE_CHANGES_LEFT_OFFSET,
        Aarch64GuestRegs::PAGE_CHANGE_PC_OFFSET,
    ];
    let count = |lowerer| slots.map(|slot| accesses(&lowerer, slot));
    assert_eq!(count(load(&[])), [1, 1]);
    assert_eq!(count(load(&[0x2000])), [1, 1]);
    assert_eq!(count(load(&[0x1000])), [0, 0]);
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
