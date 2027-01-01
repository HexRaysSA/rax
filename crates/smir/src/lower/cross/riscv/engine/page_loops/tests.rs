//! Which loops of a region get a second copy, and the options of the copies.

use std::collections::HashMap;

use super::*;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::SmirOp;
use crate::ir::types::{
    Address, ArchReg, DispSize, FunctionId, OpId, OpWidth, RiscVReg, SignExtend, SrcOperand, VReg,
};
use crate::ir::{SmirBlock, Terminator};

fn x(n: u8) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)))
}

/// Block 0, and a loop of block 1 that loads through x10 and has the operations
/// of `more`.
fn region(more: impl IntoIterator<Item = OpKind>) -> SmirFunction {
    let load = OpKind::Load {
        dst: x(5),
        addr: Address::Direct(x(10)),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let step = OpKind::Add {
        dst: x(10),
        src1: x(10),
        src2: SrcOperand::Imm(8),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0);
    let mut before = SmirBlock::new(BlockId(0), 0);
    before.set_terminator(Terminator::Branch { target: BlockId(1) });
    func.add_block(before);
    let mut body = SmirBlock::new(BlockId(1), 0x100);
    for (position, kind) in [load, step].into_iter().chain(more).enumerate() {
        body.push_op(SmirOp::new(OpId(position as u16), 0x100, kind));
    }
    body.set_terminator(Terminator::CondBranch {
        cond: x(5),
        true_target: BlockId(1),
        false_target: BlockId(2),
    });
    func.add_block(body);
    let mut after = SmirBlock::new(BlockId(2), 0x200);
    after.set_terminator(Terminator::Return { values: Vec::new() });
    func.add_block(after);
    func
}

fn options() -> RegionOptions {
    RegionOptions {
        fast_tlb: true,
        block_insn_counts: HashMap::from([(BlockId(1), 4)]),
        backedges: HashMap::from([((BlockId(1), BlockId(1)), 0x100)]),
        ..RegionOptions::default()
    }
}

/// Both copies count and stop like the loop.
#[test]
fn the_copies_have_the_options_of_the_loop() {
    let pages = PageLoops::new(&region([]), &options()).unwrap();
    let [only] = &pages.loops[..] else {
        panic!("{:?}", pages.loops);
    };
    let (slow, fast) = (only.slow, only.fast);
    let counts = &pages.options.block_insn_counts;
    assert_eq!((counts[&slow], counts[&fast], counts.len()), (4, 4, 2));
    let polls: Vec<(BlockId, Option<Role>)> = {
        let edges = pages.options.backedges.iter();
        let mut polls: Vec<_> = edges
            .map(|(&(from, to), &pc)| {
                assert_eq!(pc, 0x100);
                (from, pages.role(to))
            })
            .collect();
        polls.sort_by_key(|&(from, _)| from.0);
        polls
    };
    assert_eq!(
        polls,
        [(slow, Some(Role::Wait(0))), (fast, Some(Role::Step(0)))]
    );
    assert!(pages.is_guard(only.guard) && !pages.is_guard(fast));
}

/// The guard answers for the slice if no access of the fast copy can call the runtime,
/// which could make the slice shorter.
#[test]
fn a_copy_without_callbacks_is_covered_by_its_guard() {
    let through = |base| OpKind::Load {
        dst: x(6),
        addr: Address::Direct(base),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    // x12 stays the same, and x5 is a value that the loop has loaded.
    for (base, pass) in [(x(12), Some(4)), (x(5), None)] {
        let pages = PageLoops::new(&region([through(base)]), &options()).unwrap();
        let only = &pages.loops[0];
        assert_eq!(pages.instructions_of_pass(0), pass, "{base:?}");
        assert_eq!(pages.is_covered(only.fast), pass.is_some(), "{base:?}");
        for block in [only.slow, only.guard, BlockId(0), BlockId(2)] {
            assert!(!pages.is_covered(block), "{base:?} {block:?}");
        }
    }
}

/// The callback of CBO.ZERO, like that of an atomic access, can take
/// translations back.
#[test]
fn a_callback_keeps_the_loop_as_it_is() {
    let clear = OpKind::Store {
        src: VReg::Imm(0),
        addr: Address::BaseOffset {
            base: x(12),
            offset: 0,
            disp_size: DispSize::Auto,
        },
        width: MemWidth::B64,
    };
    assert!(PageLoops::new(&region([clear]), &options()).is_none());
    let without_tables = RegionOptions {
        fast_tlb: false,
        ..options()
    };
    assert!(PageLoops::new(&region([]), &without_tables).is_none());
}
