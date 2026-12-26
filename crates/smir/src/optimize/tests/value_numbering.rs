//! Facts that cross block boundaries, and the regions in which they may not.

use super::*;
use crate::ir::types::RiscVReg;

/// Edges of a test program: block `i` continues at the blocks `edges[i]`. A
/// block with two targets takes the first one when the flags say "equal".
struct Blocks {
    ops: Vec<Vec<OpKind>>,
    edges: Vec<Vec<u32>>,
}

const CLOSED: RegionContract<'static> = RegionContract {
    single_entry: true,
    callouts: None,
    stops_after: None,
    keep_blocks: true,
};

fn x(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(index)))
}

fn set(register: u8, value: i64) -> OpKind {
    OpKind::Mov {
        dst: x(register),
        src: SrcOperand::Imm(value),
        width: OpWidth::W64,
    }
}

fn add(dst: u8, src: u8, value: i64) -> OpKind {
    OpKind::Add {
        dst: x(dst),
        src1: x(src),
        src2: SrcOperand::Imm(value),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

fn compare(register: u8, value: i64) -> OpKind {
    OpKind::Cmp {
        src1: x(register),
        src2: SrcOperand::Imm(value),
        width: OpWidth::W64,
    }
}

impl Blocks {
    fn function(self) -> SmirFunction {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        for (index, (ops, edges)) in self.ops.into_iter().zip(self.edges).enumerate() {
            let pc = 0x1000 + 0x100 * index as u64;
            let mut block = SmirBlock::new(BlockId(index as u32), pc);
            for (position, kind) in ops.into_iter().enumerate() {
                block.push_op(SmirOp::new(
                    OpId(position as u16),
                    pc + 4 * position as u64,
                    kind,
                ));
            }
            block.terminator = match edges[..] {
                [] => Terminator::Return { values: Vec::new() },
                [target] => Terminator::Branch {
                    target: BlockId(target),
                },
                [first, second, ..] => {
                    let cond = VReg::virt(index as u32);
                    let test = OpKind::TestCondition {
                        dst: cond,
                        cond: Condition::Eq,
                    };
                    block.push_op(make_op(99, test));
                    Terminator::CondBranch {
                        cond,
                        true_target: BlockId(first),
                        false_target: BlockId(second),
                    }
                }
            };
            function.add_block(block);
        }
        function
    }
}

/// Operations that the pass removes from each block of the program.
fn removed(blocks: Blocks, contract: &RegionContract<'_>) -> Vec<usize> {
    let mut function = blocks.function();
    run_passes(&mut function, &["value-numbering"], contract).expect("the pass is registered");
    let count = |block: &SmirBlock| {
        block
            .ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Nop))
            .count()
    };
    function.blocks.iter().map(count).collect()
}

/// A branch around a write: block 3 sees the constant of block 0 only when
/// neither side changes it.
fn diamond(left: Vec<OpKind>, right: Vec<OpKind>) -> Blocks {
    Blocks {
        ops: vec![
            vec![set(1, 7), compare(9, 0)],
            left,
            right,
            vec![set(1, 7), add(3, 1, 1)],
        ],
        edges: vec![vec![1, 2], vec![3], vec![3], vec![]],
    }
}

#[test]
fn a_value_that_both_sides_agree_on_survives_the_join() {
    assert_eq!(removed(diamond(vec![], vec![]), &CLOSED), [0, 0, 0, 1]);
    // Both sides compute the same value in different ways.
    let left = vec![add(1, 2, 8), add(1, 1, -8)];
    let right = vec![add(1, 2, 0)];
    let mut blocks = diamond(left, right);
    blocks.ops[3] = vec![add(1, 2, 0)];
    assert_eq!(removed(blocks, &CLOSED), [0, 0, 0, 1]);

    let changed = diamond(vec![set(1, 8)], vec![]);
    assert_eq!(removed(changed, &CLOSED), [0, 0, 0, 0]);
}

#[test]
fn facts_stay_inside_a_block_that_can_be_entered_from_outside() {
    let open = RegionContract {
        single_entry: false,
        ..CLOSED
    };
    assert_eq!(removed(diamond(vec![], vec![]), &open), [0, 0, 0, 0]);
}

#[test]
fn a_callout_can_change_every_register() {
    let callouts = HashSet::from([BlockId(1)]);
    let contract = RegionContract {
        callouts: Some(&callouts),
        ..CLOSED
    };
    assert_eq!(removed(diamond(vec![], vec![]), &contract), [0, 0, 0, 0]);

    // The pipeline keeps the values that the callout reads.
    let mut function = diamond(vec![], vec![]).function();
    function.blocks[1].terminator = Terminator::Branch { target: BlockId(3) };
    optimize_region(&mut function, OptLevel::O2, &contract);
    assert_eq!(function.blocks.len(), 4);
    assert!(matches!(function.blocks[0].ops[0].kind, OpKind::Mov { .. }));
}

/// `x1 = 7; loop { x1 = 7; x4 = x4 + 1; <body> }`
#[test]
fn a_loop_keeps_only_what_it_does_not_write() {
    let program = |body: Vec<OpKind>| Blocks {
        ops: vec![
            vec![set(1, 7)],
            vec![set(1, 7), add(4, 4, 1), compare(4, 100)],
            body,
            vec![set(1, 7)],
        ],
        edges: vec![vec![1], vec![3, 2], vec![1], vec![]],
    };
    // The head itself writes x1, so its value is not known on entry.
    assert_eq!(removed(program(vec![]), &CLOSED), [0, 0, 0, 1]);

    let reads = |body: Vec<OpKind>| Blocks {
        ops: vec![
            vec![set(1, 7)],
            vec![add(4, 4, 1), compare(4, 100)],
            body,
            vec![set(1, 7)],
        ],
        edges: vec![vec![1], vec![3, 2], vec![1], vec![]],
    };
    assert_eq!(removed(reads(vec![add(5, 1, 0)]), &CLOSED), [0, 0, 0, 1]);
    assert_eq!(removed(reads(vec![set(1, 8)]), &CLOSED), [0, 0, 0, 0]);
    let host_call = vec![OpKind::Syscall {
        num: VReg::Imm(0),
        args: Vec::new(),
    }];
    assert_eq!(removed(reads(host_call), &CLOSED), [0, 0, 0, 0]);
}

#[test]
fn an_edge_tells_the_value_that_its_condition_tested() {
    // if x2 == 0 { x2 = 0; x3 = x2 + 5 } else { x2 = 0 }
    let blocks = Blocks {
        ops: vec![
            vec![compare(2, 0)],
            vec![set(2, 0), add(3, 2, 5)],
            vec![set(2, 0)],
        ],
        edges: vec![vec![1, 2], vec![], vec![]],
    };
    let mut function = blocks.function();
    run_passes(&mut function, &["value-numbering"], &CLOSED).expect("the pass is registered");
    let kinds = |block: usize| function.blocks[block].ops.iter().map(|op| &op.kind);
    assert!(matches!(kinds(1).next(), Some(OpKind::Nop)));
    assert!(matches!(
        kinds(1).nth(1),
        Some(OpKind::Mov {
            src: SrcOperand::Imm(5),
            ..
        })
    ));
    assert!(matches!(kinds(2).next(), Some(OpKind::Mov { .. })));
}

#[test]
fn a_repeated_comparison_decides_the_second_branch() {
    // Block 1 is reached when x2 equals 9 and tests that again.
    let blocks = Blocks {
        ops: vec![vec![compare(2, 9)], vec![compare(2, 9)], vec![], vec![]],
        edges: vec![vec![1, 3], vec![2, 3], vec![], vec![]],
    };
    let mut function = blocks.function();
    run_passes(&mut function, &["value-numbering"], &CLOSED).expect("the pass is registered");
    assert!(matches!(function.blocks[1].ops[0].kind, OpKind::Nop));
    let Terminator::Branch { target } = function.blocks[1].terminator else {
        panic!("{:?}", function.blocks[1].terminator);
    };
    assert_eq!(target, BlockId(2));
}

/// RISC-V has no status flags. Its lowerers fuse a comparison with the reader
/// behind it, and keep it for the readers in the same block only.
#[test]
fn a_guest_without_status_flags_keeps_every_comparison() {
    let compare = OpKind::Cmp {
        src1: VReg::Arch(ArchReg::RiscV(RiscVReg::X(12))),
        src2: SrcOperand::Imm(0),
        width: OpWidth::W64,
    };
    let blocks = Blocks {
        ops: vec![vec![compare.clone(), compare.clone()], vec![compare]],
        edges: vec![vec![1], vec![]],
    };
    assert_eq!(removed(blocks, &CLOSED), [0, 0]);
}

/// The stack pointer has another name for each exception level.
#[test]
fn a_write_to_another_name_ends_what_is_known() {
    let stack = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
    let set_stack = OpKind::Mov {
        dst: stack,
        src: SrcOperand::Imm(0x8000),
        width: OpWidth::W64,
    };
    let set_level = OpKind::Mov {
        dst: VReg::Arch(ArchReg::Arm(ArmReg::SpEl(1))),
        src: SrcOperand::Reg(x(1)),
        width: OpWidth::W64,
    };
    let program = |middle: Vec<OpKind>| Blocks {
        ops: vec![vec![set_stack.clone()], middle, vec![set_stack.clone()]],
        edges: vec![vec![1], vec![2], vec![]],
    };
    assert_eq!(removed(program(vec![]), &CLOSED), [0, 0, 1]);
    assert_eq!(removed(program(vec![set_level]), &CLOSED), [0, 0, 0]);
}
