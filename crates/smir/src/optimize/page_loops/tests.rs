//! Which loops get a second copy, and what the copies look like.

use std::collections::HashMap;

use super::*;
use crate::ir::CallTarget;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    Address, ArchReg, Condition, DispSize, FunctionId, MemWidth, OpId, OpWidth, RiscVReg,
    SignExtend, SrcOperand, VirtualId,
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

fn rules() -> PageLoopRules<'static> {
    PageLoopRules {
        streams: 4,
        blocks: 16,
        operations: 192,
        added_operations: 768,
        span: 512,
        fixed_span: 4096,
        step: 256,
        enters_slowly: false,
        checks_alignment: false,
        first_id: 0,
        is_suitable: &|_| true,
        can_use: &|_, _| true,
        weight: &|_| 8,
    }
}

fn streams(ops: Vec<OpKind>) -> Vec<Stream> {
    PageLoops::new(&single_loop(ops), &rules()).map_or(Vec::new(), |pages| {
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
        load(at(13, -8), MemWidth::B8),
        store(at(13, 8), MemWidth::B8),
    ]);
    let stream = |register, low, span, writes, step, base| Stream {
        terms: vec![(x(register), 0)],
        low,
        span,
        writes,
        step: (step, step),
        base,
        alignment: None,
    };
    assert_eq!(
        found,
        [
            stream(10, 0, 17, false, 8, None),
            stream(12, 0, 8, true, 8, None),
            stream(13, -8, 24, true, 0, Some(x(13))),
        ]
    );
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
        terms: vec![(x(12), 0), (x(10), 2)],
        low: 16,
        span: 4,
        writes: false,
        step: (-4, -4),
        base: Some(x(12)),
        alignment: None,
    };
    assert_eq!(found, [expected]);
}

/// An operand of 16 or 32 bytes that has to be aligned.
fn aligned(offset: i64, alignment: u8) -> [OpKind; 2] {
    let addr = at(10, offset);
    let width = match alignment {
        16 => MemWidth::B16,
        _ => MemWidth::B32,
    };
    let check = OpKind::X86CheckAlignment {
        addr: addr.clone(),
        alignment,
    };
    [check, load(addr, width)]
}

/// One condition for the first iteration covers every access of the stream, or an
/// access does not use it.
#[test]
fn the_guard_checks_the_alignment_of_a_stream() {
    let with_check = PageLoopRules {
        checks_alignment: true,
        ..rules()
    };
    // The operands, the step, and the condition with the span of the stream.
    type Case<'a> = (&'a [(i64, u8)], i64, Option<(u8, i64)>, u32);
    let cases: [Case; 5] = [
        (&[(8, 16)], 16, Some((16, 8)), 16),
        (&[(0, 16), (48, 32)], 32, Some((32, 48)), 80),
        (&[(0, 32), (16, 16)], -64, Some((32, 0)), 32),
        // Never both.
        (&[(0, 16), (8, 16)], 16, Some((16, 0)), 16),
        // The larger condition does not follow the step.
        (&[(0, 32), (0, 16)], 16, Some((16, 0)), 16),
    ];
    for (operands, step, expected, span) in cases {
        let ops = operands
            .iter()
            .flat_map(|&(offset, alignment)| aligned(offset, alignment))
            .chain([add(10, step)]);
        let pages = PageLoops::new(&single_loop(ops.collect()), &with_check).unwrap();
        let first = &pages.loops[0].streams[0];
        let expected = expected.map(|(bytes, distance)| Alignment { bytes, distance });
        assert_eq!(
            (first.alignment, first.span),
            (expected, span),
            "{operands:?} step {step}"
        );
    }
    let half_a_step = [aligned(0, 16).to_vec(), vec![add(10, 8)]].concat();
    assert!(PageLoops::new(&single_loop(half_a_step.clone()), &with_check).is_none());
    // The access checks its operand itself.
    let found = streams(half_a_step);
    assert_eq!(found[0].alignment, None);
}

/// The index is a byte from memory. The table with its entries has one stream.
#[test]
fn a_table_has_one_translation() {
    let mask = |mask| OpKind::And {
        dst: x(6),
        src1: x(5),
        src2: SrcOperand::Imm(mask),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    let entry = Address::BaseIndexScale {
        base: Some(x(12)),
        index: x(6),
        scale: 8,
        disp: 0,
        disp_size: DispSize::Auto,
    };
    let table = |bits| {
        streams(vec![
            load(at(10, 0), MemWidth::B8),
            mask(bits),
            load(entry.clone(), MemWidth::B8),
            add(10, 8),
        ])
    };
    let expected = Stream {
        terms: vec![(x(12), 0)],
        low: 0,
        span: 2048,
        writes: false,
        step: (0, 0),
        base: Some(x(12)),
        alignment: None,
    };
    assert_eq!(table(0xff)[1], expected);
    // Tables larger than a page need more than one.
    assert_eq!(table(0x1ff)[1].span, 4096);
    assert_eq!(table(0x3ff).len(), 1);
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
    let func = single_loop(vec![access, add(10, 8)]);
    assert!(PageLoops::new(&func, &rules()).is_some());
    for refused in [
        PageLoopRules {
            is_suitable: &|block| block.id != BlockId(1),
            ..rules()
        },
        PageLoopRules {
            can_use: &|_, position| position != 0,
            ..rules()
        },
        PageLoopRules {
            operations: 3,
            ..rules()
        },
    ] {
        assert!(PageLoops::new(&func, &refused).is_none());
    }
}

/// 1: `first`; branch to 2 or 3   2: `side`
/// 3: x10 += 8; x12 += 8; branch to 1 or 4
fn loop_with_a_side(first: OpKind, side: Vec<OpKind>) -> SmirFunction {
    let (compare, terminator) = branch(2, 3);
    let head = std::iter::once(first).chain(compare).collect();
    let (compare, end) = branch(1, 4);
    let tail = [add(10, 8), add(12, 8)]
        .into_iter()
        .chain(compare)
        .collect();
    function(vec![
        (Vec::new(), Terminator::Branch { target: BlockId(1) }),
        (head, terminator),
        (side, Terminator::Branch { target: BlockId(3) }),
        (tail, end),
        leave(),
    ])
}

#[test]
fn an_access_on_one_path_does_not_make_a_stream() {
    let first = load(at(10, 0), MemWidth::B8);
    let side = vec![
        store(at(12, 0), MemWidth::B8),
        load(at(10, 8), MemWidth::B8),
        store(at(10, 0), MemWidth::B8),
    ];
    let pages = PageLoops::new(&loop_with_a_side(first, side), &rules()).unwrap();
    let [only] = &pages.loops[..] else {
        panic!("{:?}", pages.loops);
    };
    let expected = Stream {
        terms: vec![(x(10), 0)],
        low: 0,
        span: 16,
        writes: false,
        step: (8, 8),
        base: None,
        alignment: None,
    };
    assert_eq!(only.streams, [expected]);
    // The load on the side uses the translation, the stores do not.
    let mut positions: Vec<usize> = pages.accesses.keys().map(|&(_, p)| p).collect();
    positions.sort_unstable();
    assert_eq!(positions, [0, 1]);
}

/// Native code can execute the load and the store of an instruction with one
/// translation, so that both need one for writes.
#[test]
fn an_update_on_one_path_does_not_use_a_translation_for_loads() {
    let slot = || at(10, 8);
    let update = vec![load(slot(), MemWidth::B8), store(slot(), MemWidth::B8)];
    let shares = |first: OpKind| {
        let pages = PageLoops::new(&loop_with_a_side(first, update.clone()), &rules()).unwrap();
        let side = pages.loops[0].fast_copy(BlockId(2)).unwrap();
        let stream = pages.stream_of_block(pages.func.get_block(side).unwrap());
        assert_eq!(pages.stream(side, 0), stream);
        assert_eq!(pages.stream(side, 1), stream);
        stream.is_some()
    };
    assert!(!shares(load(at(10, 0), MemWidth::B8)));
    assert!(shares(store(at(10, 0), MemWidth::B8)));
}

/// Edges with the guest address at which the loop resumes.
fn edges(pairs: &[(BlockId, BlockId)]) -> HashMap<(BlockId, BlockId), u64> {
    pairs.iter().map(|&edge| (edge, 0x100)).collect()
}

#[test]
fn the_copies_are_entered_through_their_guard() {
    let func = single_loop(vec![load(at(10, 0), MemWidth::B8), add(10, 8)]);
    for enters_slowly in [false, true] {
        let rules = PageLoopRules {
            enters_slowly,
            ..rules()
        };
        let pages = PageLoops::new(&func, &rules).unwrap();
        let PageLoop {
            slow,
            fast,
            guard,
            step,
            wait,
            entry,
            ..
        } = pages.loops[0];
        assert_eq!(slow, BlockId(1));
        let roles = [guard, step, wait].map(|id| pages.role(id));
        assert_eq!(
            roles,
            [Role::Guard(0), Role::Step(0), Role::Wait(0)].map(Some)
        );
        let next = |id| {
            let block = pages.func.get_block(id).unwrap();
            assert!(id == BlockId(0) || id == BlockId(2) || block.guest_pc == 0x100);
            block.terminator.successors()
        };
        assert_eq!(next(BlockId(0)), [entry]);
        if enters_slowly {
            assert_eq!(pages.role(entry), Some(Role::Enter(0)));
            assert_eq!(next(entry), [slow]);
        } else {
            assert_eq!(entry, guard);
        }
        assert_eq!(next(guard), [fast, slow]);
        assert_eq!(next(slow), [wait, BlockId(2)]);
        assert_eq!(next(wait), [guard, slow]);
        assert_eq!(next(fast), [step, BlockId(2)]);
        assert_eq!(next(step), [guard, fast]);
        assert_eq!(pages.original(fast), Some(slow));
        assert_eq!(pages.original(slow), None);
        assert_eq!((pages.weight(fast), pages.weight(slow)), (8, 1));

        // Both copies count and stop like the loop.
        let mut counts = HashMap::from([(BlockId(1), 4), (BlockId(2), 1)]);
        pages.copy_values(&mut counts);
        assert_eq!((counts[&slow], counts[&fast], counts.len()), (4, 4, 3));
        assert_eq!(
            pages.map_edges(&edges(&[(slow, slow)])),
            edges(&[(slow, wait), (fast, step)])
        );
        assert_eq!(
            pages.map_edges(&edges(&[(BlockId(0), slow), (slow, BlockId(2))])),
            edges(&[(BlockId(0), entry), (slow, BlockId(2)), (fast, BlockId(2))])
        );
    }
}

#[test]
fn an_edge_inside_the_loop_stays_in_its_copy() {
    let access = load(at(10, 0), MemWidth::B8);
    let func = loop_with_a_side(access.clone(), vec![access]);
    let pages = PageLoops::new(&func, &rules()).unwrap();
    let found = &pages.loops[0];
    let copy = |block| found.fast_copy(BlockId(block)).unwrap();
    assert_eq!(found.fast_copy(BlockId(4)), None);
    let blocks: Vec<BlockId> = found.blocks().collect();
    assert_eq!(blocks, [1, 2, 3].map(BlockId));
    assert_eq!(
        pages.map_edges(&edges(&[(BlockId(2), BlockId(3))])),
        edges(&[(BlockId(2), BlockId(3)), (copy(2), copy(3))])
    );
    let next = |id| pages.func.get_block(id).unwrap().terminator.successors();
    assert_eq!(next(copy(1)), [copy(2), copy(3)]);
    assert_eq!(next(copy(3)), [found.step, BlockId(4)]);

    // The slow copy can take over behind a block with one successor.
    assert_eq!(pages.slow_successor(copy(2)), Some(BlockId(3)));
    assert_eq!(pages.slow_successor(copy(1)), None);
    assert_eq!(pages.slow_successor(BlockId(2)), None);
}

/// A caller can use numbers of blocks that the function does not have.
#[test]
fn new_blocks_have_numbers_of_their_own() {
    let func = single_loop(vec![load(at(10, 0), MemWidth::B8), add(10, 8)]);
    for (first_id, expected) in [(0, 3), (2, 3), (70, 70)] {
        let rules = PageLoopRules {
            first_id,
            ..rules()
        };
        let pages = PageLoops::new(&func, &rules).unwrap();
        let blocks = pages.func.blocks.iter().map(|block| block.id);
        let new = blocks.filter(|id| func.get_block(*id).is_none());
        assert_eq!(new.map(|id| id.0).min(), Some(expected));
    }
}

/// The function that a block calls returns to the guard.
#[test]
fn a_loop_behind_a_call_is_entered_through_its_guard() {
    let mut func = single_loop(vec![load(at(10, 0), MemWidth::B8), add(10, 8)]);
    func.blocks[0].terminator = Terminator::Call {
        target: CallTarget::GuestAddr(0x1000),
        args: Vec::new(),
        continuation: BlockId(1),
    };
    let pages = PageLoops::new(&func, &rules()).unwrap();
    let caller = pages.func.get_block(BlockId(0)).unwrap();
    assert_eq!(caller.terminator.successors(), [pages.loops[0].guard]);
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
    let pages = PageLoops::new(&func, &rules()).unwrap();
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
    let pages = PageLoops::new(&func, &rules()).unwrap();
    assert_eq!(pages.loops.len(), 1);
    assert_eq!(pages.loops[0].slow, BlockId(2));
}
