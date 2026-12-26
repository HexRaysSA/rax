//! Which loops get a second copy, and what the copies look like.

use super::*;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::SmirOp;
use crate::ir::types::{
    Address, ArchReg, Condition, DispSize, FunctionId, OpId, OpWidth, RiscVReg, SignExtend,
    SrcOperand, VirtualId,
};

fn x(n: u8) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)))
}

fn add(n: u8, value: i64) -> OpKind {
    OpKind::Add {
        dst: x(n),
        src1: x(n),
        src2: SrcOperand::Imm(value),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

fn at(base: u8, offset: i64) -> Address {
    Address::BaseOffset {
        base: x(base),
        offset,
        disp_size: DispSize::Auto,
    }
}

fn load(addr: Address, width: MemWidth) -> OpKind {
    OpKind::Load {
        dst: x(5),
        addr,
        width,
        sign: SignExtend::Zero,
    }
}

fn store(addr: Address, width: MemWidth) -> OpKind {
    OpKind::Store {
        src: x(5),
        addr,
        width,
    }
}

const CONDITION: VReg = VReg::Virtual(VirtualId(0));

/// Continue in `taken` while x10 is not x11, and in `other` after that.
fn branch(taken: u32, other: u32) -> (Vec<OpKind>, Terminator) {
    let compare = OpKind::Cmp {
        src1: x(10),
        src2: SrcOperand::Reg(x(11)),
        width: OpWidth::W64,
    };
    let set = OpKind::SetCC {
        dst: CONDITION,
        cond: Condition::Ne,
        width: OpWidth::W64,
    };
    let terminator = Terminator::CondBranch {
        cond: CONDITION,
        true_target: BlockId(taken),
        false_target: BlockId(other),
    };
    (vec![compare, set], terminator)
}

fn function(blocks: Vec<(Vec<OpKind>, Terminator)>) -> SmirFunction {
    let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0);
    for (index, (ops, terminator)) in blocks.into_iter().enumerate() {
        let pc = 0x100 * index as u64;
        let mut block = SmirBlock::new(BlockId(index as u32), pc);
        for (position, kind) in ops.into_iter().enumerate() {
            block.push_op(SmirOp::new(OpId(position as u16), pc, kind));
        }
        block.set_terminator(terminator);
        func.add_block(block);
    }
    func
}

fn leave() -> (Vec<OpKind>, Terminator) {
    (Vec::new(), Terminator::Return { values: Vec::new() })
}

/// Block 0, a loop of block 1 with `ops`, and block 2.
fn single_loop(ops: Vec<OpKind>) -> SmirFunction {
    let (compare, terminator) = branch(1, 2);
    let body = ops.into_iter().chain(compare).collect();
    let jump = Terminator::Branch { target: BlockId(1) };
    function(vec![(Vec::new(), jump), (body, terminator), leave()])
}

fn options() -> RegionOptions {
    RegionOptions {
        fast_tlb: true,
        block_insn_counts: HashMap::from([(BlockId(1), 4)]),
        backedges: HashMap::from([((BlockId(1), BlockId(1)), 0x100)]),
        ..RegionOptions::default()
    }
}

fn streams(ops: Vec<OpKind>) -> Vec<Stream> {
    PageLoops::new(&single_loop(ops), &options()).map_or(Vec::new(), |pages| {
        assert_eq!(pages.loops.len(), 1);
        pages.loops[0].streams.clone()
    })
}

#[test]
fn accesses_with_one_base_share_a_stream() {
    let found = streams(vec![
        load(at(10, 4), MemWidth::B4),
        store(at(12, 0), MemWidth::B8),
        load(at(10, 0), MemWidth::B4),
        add(10, 8),
        load(at(10, 8), MemWidth::B1),
        add(12, 8),
    ]);
    let stream = |register, span, writes| Stream {
        terms: vec![(register, 0)],
        low: 0,
        span,
        writes,
        step: (8, 8),
    };
    assert_eq!(found, [stream(10, 17, false), stream(12, 8, true)]);
}

#[test]
fn an_index_steps_with_its_scale() {
    let indexed = Address::BaseIndexScale {
        base: Some(x(12)),
        index: x(10),
        scale: 4,
        disp: 16,
        disp_size: DispSize::Auto,
    };
    let found = streams(vec![load(indexed, MemWidth::B4), add(10, -1)]);
    let expected = Stream {
        terms: vec![(10, 2), (12, 0)],
        low: 16,
        span: 4,
        writes: false,
        step: (-4, -4),
    };
    assert_eq!(found, [expected]);
}

/// The next address of a list comes from memory, and a page has no more than
/// a few steps of 1 KiB.
#[test]
fn other_addresses_keep_the_loop_as_it_is() {
    let chase = OpKind::Load {
        dst: x(10),
        addr: at(10, 0),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    assert_eq!(streams(vec![chase]), []);
    let access = load(at(10, 0), MemWidth::B8);
    assert_eq!(streams(vec![access.clone(), add(10, 1024)]), []);
    assert_eq!(streams(vec![add(10, 8)]), []);
    // The callback of CBO.ZERO, like that of an atomic access, can take
    // translations back.
    let clear = OpKind::Store {
        src: VReg::Imm(0),
        addr: at(12, 0),
        width: MemWidth::B64,
    };
    assert_eq!(streams(vec![access, clear, add(10, 8)]), []);
}

#[test]
fn an_access_on_one_path_does_not_make_a_stream() {
    // 1: x5 = [x10]; branch to 2 or 3   2: [x12] = x5; [x10 + 8]
    // 3: x10 += 8; x12 += 8; branch to 1 or 4
    let (compare, terminator) = branch(2, 3);
    let head = std::iter::once(load(at(10, 0), MemWidth::B8))
        .chain(compare)
        .collect();
    let side = vec![
        store(at(12, 0), MemWidth::B8),
        load(at(10, 8), MemWidth::B8),
        store(at(10, 0), MemWidth::B8),
    ];
    let (compare, end) = branch(1, 4);
    let tail = [add(10, 8), add(12, 8)]
        .into_iter()
        .chain(compare)
        .collect();
    let func = function(vec![
        (Vec::new(), Terminator::Branch { target: BlockId(1) }),
        (head, terminator),
        (side, Terminator::Branch { target: BlockId(3) }),
        (tail, end),
        leave(),
    ]);
    let pages = PageLoops::new(&func, &options()).unwrap();
    let [only] = &pages.loops[..] else {
        panic!("{:?}", pages.loops);
    };
    let expected = Stream {
        terms: vec![(10, 0)],
        low: 0,
        span: 16,
        writes: false,
        step: (8, 8),
    };
    assert_eq!(only.streams, [expected]);
    // The load on the side uses the translation, the stores do not.
    let mut positions: Vec<usize> = pages.accesses.keys().map(|&(_, p)| p).collect();
    positions.sort_unstable();
    assert_eq!(positions, [0, 1]);
}

#[test]
fn the_copies_are_entered_through_their_guard() {
    let func = single_loop(vec![load(at(10, 0), MemWidth::B8), add(10, 8)]);
    let pages = PageLoops::new(&func, &options()).unwrap();
    let PageLoop {
        slow, fast, guard, ..
    } = pages.loops[0];
    assert_eq!(slow, BlockId(1));
    let role = |wanted: Role| {
        let found = pages.roles.iter().find(|(_, role)| **role == wanted);
        *found.unwrap().0
    };
    let (wait, step) = (role(Role::Wait(0)), role(Role::Step(0)));
    let next = |id| {
        let block = pages.func.get_block(id).unwrap();
        assert!(id == BlockId(0) || id == BlockId(2) || block.guest_pc == 0x100);
        block.terminator.successors()
    };
    assert_eq!(next(BlockId(0)), [guard]);
    assert_eq!(next(guard), [fast, slow]);
    assert_eq!(next(slow), [wait, BlockId(2)]);
    assert_eq!(next(wait), [guard, slow]);
    assert_eq!(next(fast), [step, BlockId(2)]);
    assert_eq!(next(step), [guard, fast]);
    // Both copies count and stop like the loop.
    let counts = &pages.options.block_insn_counts;
    assert_eq!((counts[&slow], counts[&fast]), (4, 4));
    let edges = HashMap::from([((slow, wait), 0x100), ((fast, step), 0x100)]);
    assert_eq!(pages.options.backedges, edges);
}

/// A region can start with a loop.
#[test]
fn a_loop_at_the_entry_is_entered_like_any_other() {
    let (compare, terminator) = branch(0, 1);
    let body = [load(at(10, 0), MemWidth::B8), add(10, 8)]
        .into_iter()
        .chain(compare)
        .collect();
    let func = function(vec![(body, terminator), leave()]);
    let pages = PageLoops::new(&func, &options()).unwrap();
    assert_eq!(pages.role(pages.func.entry), Some(Role::Guard(0)));
}

#[test]
fn only_the_innermost_loop_is_copied() {
    // 1: [x12]   2: loop over [x10]   3: branch to 1 or 4
    let (compare, terminator) = branch(2, 3);
    let inner = [load(at(10, 0), MemWidth::B8), add(10, 8)]
        .into_iter()
        .chain(compare)
        .collect();
    let (compare, outer) = branch(1, 4);
    let func = function(vec![
        (Vec::new(), Terminator::Branch { target: BlockId(1) }),
        (
            vec![load(at(12, 0), MemWidth::B8), add(12, 8)],
            Terminator::Branch { target: BlockId(2) },
        ),
        (inner, terminator),
        (compare, outer),
        leave(),
    ]);
    let pages = PageLoops::new(&func, &options()).unwrap();
    assert_eq!(pages.loops.len(), 1);
    assert_eq!(pages.loops[0].slow, BlockId(2));
}
