//! Definitions that only the exit of a refused memory access observes.

use super::*;
use crate::ir::ops::{
    X86EnterOp, X86FarReturnOp, X86LeaveOp, X86LeaveWidth, X86SystemSelector,
    X86SystemSelectorLoadOp, X86SystemSelectorSource, X86X87ControlKind,
};

const X1: VReg = VReg::Arch(ArchReg::Arm(ArmReg::X(1)));
const X5: VReg = VReg::Arch(ArchReg::Arm(ArmReg::X(5)));
const X6: VReg = VReg::Arch(ArchReg::Arm(ArmReg::X(6)));

fn v(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(index)))
}

/// One access of each kind that a native region can refuse.
fn accesses() -> [OpKind; 6] {
    let addr = Address::Direct(X1);
    [
        OpKind::Load {
            dst: X6,
            addr: addr.clone(),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        },
        OpKind::Store {
            src: X6,
            addr: addr.clone(),
            width: MemWidth::B8,
        },
        OpKind::VLoad {
            dst: v(0),
            addr: addr.clone(),
            width: VecWidth::V128,
        },
        OpKind::VStore {
            src: v(0),
            addr: addr.clone(),
            width: VecWidth::V128,
        },
        OpKind::LoadPair {
            dst1: v(0),
            dst2: v(1),
            addr: addr.clone(),
            width: MemWidth::B16,
        },
        OpKind::StorePair {
            src1: v(0),
            src2: v(1),
            addr,
            width: MemWidth::B16,
        },
    ]
}

fn cmp(immediate: i64) -> OpKind {
    OpKind::Cmp {
        src1: X6,
        src2: SrcOperand::Imm(immediate),
        width: OpWidth::W64,
    }
}

fn set_x5(value: i64) -> OpKind {
    OpKind::Mov {
        dst: X5,
        src: SrcOperand::Imm(value),
        width: OpWidth::W64,
    }
}

/// Flags and X5 are defined before `access` and overwritten on every path
/// after it.
fn overwritten_after(access: OpKind, precise_memory_exits: bool) -> SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    let taken = builder.create_block(0x1014);
    let not_taken = builder.create_block(0x1018);
    let equal = builder.alloc_vreg();
    builder.push_op(0x1000, cmp(1));
    builder.push_op(0x1004, set_x5(1));
    builder.push_op(0x1008, access);
    builder.push_op(0x100c, cmp(2));
    builder.push_op(
        0x1010,
        OpKind::TestCondition {
            dst: equal,
            cond: Condition::Eq,
        },
    );
    builder.set_terminator(Terminator::CondBranch {
        cond: equal,
        true_target: taken,
        false_target: not_taken,
    });
    for (block, value) in [(taken, 2), (not_taken, 3)] {
        builder.switch_to_block(block);
        builder.push_op(0x1014, set_x5(value));
        builder.set_terminator(Terminator::Return { values: vec![] });
    }
    let mut function = builder.finish();
    function.attrs.precise_memory_exits = precise_memory_exits;
    function
}

fn has_op(function: &SmirFunction, wanted: &OpKind) -> bool {
    let wanted = format!("{wanted:?}");
    function
        .blocks
        .iter()
        .flat_map(|block| &block.ops)
        .any(|op| format!("{:?}", op.kind) == wanted)
}

#[test]
fn a_refused_access_observes_flags_and_registers_that_are_overwritten_later() {
    for access in accesses() {
        for level in [OptLevel::O1, OptLevel::O2] {
            let mut function = overwritten_after(access.clone(), true);
            optimize_function(&mut function, level);
            assert!(has_op(&function, &cmp(1)), "{access:?} {level:?}: flags");
            assert!(has_op(&function, &set_x5(1)), "{access:?} {level:?}: X5");
            assert!(has_op(&function, &access), "{access:?} {level:?}: access");
        }
    }
}

#[test]
fn definitions_are_dead_when_accesses_cannot_exit() {
    for access in accesses() {
        let mut function = overwritten_after(access.clone(), false);
        optimize_function(&mut function, OptLevel::O2);
        assert!(!has_op(&function, &cmp(1)), "{access:?}: flags");
        assert!(!has_op(&function, &set_x5(1)), "{access:?}: X5");
        assert!(has_op(&function, &access), "{access:?}: access");
    }
}

/// Protection and stack checks, a disabled unit and the end of the native
/// region let the interpreter take over at these operations without a refused
/// access.
#[test]
fn a_system_operation_with_an_access_always_exits() {
    let addr = Address::Direct(X1);
    let operations = [
        OpKind::X86SystemSelectorLoad(X86SystemSelectorLoadOp {
            selector: X86SystemSelector::Gs,
            source: X86SystemSelectorSource::Stack {
                stack_pointer: X1,
                width: MemWidth::B8,
            },
            requires_apx: false,
            next_pc: 0x100c,
        }),
        OpKind::X86FarReturn(X86FarReturnOp {
            target: X6,
            offset_width: OpWidth::W64,
            pop_bytes: 0,
            requires_apx: false,
            next_pc: 0x100c,
        }),
        OpKind::X86Leave(X86LeaveOp {
            width: X86LeaveWidth::W64,
            requires_apx: false,
            next_pc: 0x100c,
        }),
        OpKind::X86Enter(X86EnterOp {
            allocation_size: 16,
            nesting_level: 0,
            width: OpWidth::W64,
            requires_apx: false,
            next_pc: 0x100c,
        }),
        OpKind::X86LoadMxcsr {
            addr: addr.clone(),
            requires_apx: false,
            next_pc: 0x100c,
        },
        OpKind::X86X87Control {
            kind: X86X87ControlKind::LoadControlWord,
            addr: Some(addr),
        },
    ];
    for operation in operations {
        for level in [OptLevel::O1, OptLevel::O2] {
            let mut function = overwritten_after(operation.clone(), false);
            optimize_function(&mut function, level);
            assert!(has_op(&function, &cmp(1)), "{operation:?} {level:?}: flags");
            assert!(has_op(&function, &set_x5(1)), "{operation:?} {level:?}: X5");
        }
    }
}

#[test]
fn an_exit_does_not_revive_definitions_that_follow_it() {
    for access in accesses() {
        let mut function = overwritten_after(access.clone(), true);
        // A definition after the last access is dead as before.
        let entry = &mut function.blocks[0];
        entry.ops.insert(3, make_op(9, cmp(7)));
        entry.ops.insert(4, make_op(10, set_x5(7)));
        optimize_function(&mut function, OptLevel::O2);
        assert!(!has_op(&function, &cmp(7)), "{access:?}: flags");
        assert!(has_op(&function, &cmp(2)), "{access:?}: live flags");
    }
}
