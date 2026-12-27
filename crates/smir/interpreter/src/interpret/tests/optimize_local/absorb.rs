//! Shifts and constants that their only reader takes over.

use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, MemWidth, OpWidth, ShiftOp, SignExtend, SrcOperand};
use rax_smir::optimize::{RegionContract, run_passes};

use super::{BOUNDARIES, Guest, I, Operand, Ops, R, WORD_WIDTHS, execute, function};

type Binary = fn(Ops, u8, u8, Operand) -> OpKind;

/// Operations with a second operand, and whether the operands may change
/// places.
const BINARY: [(Binary, bool); 6] = [
    (Ops::add, true),
    (Ops::sub, false),
    (Ops::and, true),
    (Ops::or, true),
    (Ops::xor, true),
    (Ops::and_not, false),
];

const SHIFTS: [(Binary, ShiftOp); 3] = [
    (Ops::shl, ShiftOp::Lsl),
    (Ops::shr, ShiftOp::Lsr),
    (Ops::sar, ShiftOp::Asr),
];

/// Run the pass over a function of one block and compare the runs before and
/// after it. Returns the remaining operations.
fn run_and_compare(guest: Guest, kinds: &[OpKind]) -> Vec<OpKind> {
    let original = function(kinds);
    let mut optimized = original.clone();
    let passes = ["absorbed-definitions"];
    let changes = run_passes(&mut optimized, &passes, &RegionContract::default())
        .expect("the pass is registered");
    let result: Vec<OpKind> = optimized.blocks[0]
        .ops
        .iter()
        .map(|op| op.kind.clone())
        .collect();
    if changes != 0 {
        for (position, &first) in BOUNDARIES.iter().enumerate() {
            for (offset, &second) in BOUNDARIES.iter().enumerate() {
                let third = BOUNDARIES[(position + offset) % BOUNDARIES.len()];
                let inputs = [first, second, third];
                let mut expected = execute(guest, &original, inputs);
                let mut actual = execute(guest, &optimized, inputs);
                if guest == Guest::RiscV {
                    // RISC-V has no status flags.
                    expected.rflags = 0;
                    actual.rflags = 0;
                }
                assert_eq!(
                    actual, expected,
                    "{guest:?} inputs {inputs:x?}\n{kinds:#?}\nbecame\n{result:#?}"
                );
            }
        }
    }
    result
}

fn absorb(kinds: &[OpKind]) -> Vec<OpKind> {
    run_and_compare(Guest::RiscV, kinds)
}

fn riscv(width: OpWidth) -> Ops {
    Ops {
        guest: Guest::RiscV,
        width,
    }
}

fn assert_unchanged(guest: Guest, kinds: &[OpKind]) {
    let result = run_and_compare(guest, kinds);
    assert_eq!(format!("{result:#?}"), format!("{kinds:#?}"));
}

/// The shifted operand of `kind`.
fn shifted_operand(kind: &OpKind) -> Option<(ShiftOp, u8)> {
    let (OpKind::Add { src2, .. }
    | OpKind::Sub { src2, .. }
    | OpKind::And { src2, .. }
    | OpKind::Or { src2, .. }
    | OpKind::Xor { src2, .. }
    | OpKind::AndNot { src2, .. }) = kind
    else {
        return None;
    };
    match *src2 {
        SrcOperand::Shifted { shift, amount, .. } => Some((shift, amount)),
        _ => None,
    }
}

#[test]
fn a_shift_becomes_an_operand_of_its_only_reader() {
    for width in WORD_WIDTHS {
        for (shift, expected) in SHIFTS {
            for (operation, commutes) in BINARY {
                for amount in [1, 2, 3, 4, 7, 16, ops_bits(width) / 2, ops_bits(width) - 1] {
                    let ops = riscv(width);
                    let count = || I(amount);
                    // The shift may overwrite its own source, and the reader the
                    // shifted value or another register.
                    let mut sequences = vec![
                        vec![shift(ops, 3, 0, count()), operation(ops, 3, 1, R(3))],
                        vec![shift(ops, 0, 0, count()), operation(ops, 0, 1, R(0))],
                        vec![
                            shift(ops, 0, 0, count()),
                            operation(ops, 4, 0, R(0)),
                            ops.mov(0, I(5)),
                        ],
                        vec![
                            shift(ops, 0, 0, count()),
                            operation(ops, 4, 1, R(0)),
                            ops.mov(0, I(5)),
                        ],
                        vec![
                            shift(ops, 3, 0, count()),
                            ops.mov(5, R(1)),
                            operation(ops, 0, 2, R(3)),
                            ops.mov(3, R(5)),
                        ],
                    ];
                    let double_read = 2;
                    if commutes {
                        sequences.push(vec![shift(ops, 3, 0, count()), operation(ops, 3, 3, R(1))]);
                    }
                    for (index, kinds) in sequences.iter().enumerate() {
                        let result = absorb(kinds);
                        let operand = result.iter().find_map(shifted_operand);
                        let expected = (index != double_read).then_some((expected, amount as u8));
                        assert_eq!(operand, expected, "{kinds:#?}\nbecame\n{result:#?}");
                        let removed = usize::from(expected.is_some());
                        assert_eq!(result.len(), kinds.len() - removed);
                    }
                }
            }
        }
    }
}

fn ops_bits(width: OpWidth) -> i64 {
    riscv(width).bits()
}

#[test]
fn the_low_half_of_a_wide_left_shift_is_an_operand_of_a_word_operation() {
    let (wide, narrow) = (riscv(OpWidth::W64), riscv(OpWidth::W32));
    for amount in [1, 5, 31] {
        let result = absorb(&[wide.shl(3, 0, I(amount)), narrow.add(3, 1, R(3))]);
        assert_eq!(
            result.iter().find_map(shifted_operand),
            Some((ShiftOp::Lsl, amount as u8))
        );
    }
    let unchanged = [
        // The whole low half is zero.
        vec![wide.shl(3, 0, I(32)), narrow.add(3, 1, R(3))],
        // The low half of the result has bits of the upper half of the source.
        vec![wide.shr(3, 0, I(4)), narrow.add(3, 1, R(3))],
        vec![wide.sar(3, 0, I(4)), narrow.sub(3, 1, R(3))],
        // The wide reader sees zeros above the narrow result.
        vec![narrow.shl(3, 0, I(4)), wide.add(3, 1, R(3))],
        vec![narrow.sar(3, 0, I(4)), wide.or(3, 1, R(3))],
    ];
    for kinds in unchanged {
        assert_unchanged(Guest::RiscV, &kinds);
    }
}

#[test]
fn a_shift_stays_when_its_result_or_its_source_does_not_allow_the_move() {
    let ops = riscv(OpWidth::W64);
    let unchanged = [
        // The result is observable at the end of the block.
        vec![ops.shl(3, 0, I(4)), ops.add(4, 1, R(3))],
        // Another operation reads it.
        vec![
            ops.shl(3, 0, I(4)),
            ops.add(4, 1, R(3)),
            ops.xor(3, 3, R(1)),
        ],
        // The source has another value at the reader.
        vec![ops.shl(3, 0, I(4)), ops.mov(0, R(1)), ops.add(3, 1, R(3))],
        // The first operand of a difference has no shifted form.
        vec![ops.shl(3, 0, I(4)), ops.sub(3, 3, R(1))],
        vec![ops.shl(3, 0, I(4)), ops.and_not(3, 3, R(1))],
        // A count in a register.
        vec![ops.shl(3, 0, R(1)), ops.add(3, 1, R(3))],
    ];
    for kinds in unchanged {
        assert_unchanged(Guest::RiscV, &kinds);
    }
}

#[test]
fn a_shift_stays_when_the_interpreter_can_observe_its_result() {
    let ops = riscv(OpWidth::W64);
    let load = OpKind::Load {
        dst: ops.r(6),
        addr: Address::Direct(ops.r(2)),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let sequences = [
        [
            ops.shl(3, 0, I(4)),
            load.clone(),
            ops.add(3, 1, R(3)),
            ops.mov(3, I(0)),
        ],
        [
            ops.shl(3, 0, I(4)),
            ops.add(4, 1, R(3)),
            load,
            ops.mov(3, I(0)),
        ],
    ];
    for kinds in sequences {
        for precise_memory_exits in [false, true] {
            let mut function = function(&kinds);
            function.attrs.precise_memory_exits = precise_memory_exits;
            let passes = ["absorbed-definitions"];
            let changes = run_passes(&mut function, &passes, &RegionContract::default());
            assert_eq!(changes, Some(usize::from(!precise_memory_exits)));
        }
    }
}

#[test]
fn one_constant_replaces_the_two_steps_that_build_it() {
    let (wide, narrow) = (riscv(OpWidth::W64), riscv(OpWidth::W32));
    let cases = [
        // LUI and ADDI, with a positive and a negative low part.
        (
            vec![wide.mov(3, I(0x1234_5000)), wide.add(3, 3, I(0x678))],
            0x1234_5678i64,
        ),
        (
            vec![wide.mov(3, I(-0x8000_0000)), wide.add(3, 3, I(-1))],
            -0x8000_0001,
        ),
        // LUI and ADDIW.
        (
            vec![
                wide.mov(3, I(0x7fff_f000)),
                narrow.add(4, 3, I(0xfff)),
                wide.mov(3, I(0)),
            ],
            0x7fff_ffff,
        ),
        // ADDI and SLLI, then ADDI.
        (
            vec![
                wide.mov(3, I(0x1001)),
                wide.shl(3, 3, I(16)),
                wide.add(3, 3, I(0x55)),
            ],
            0x1001_0055,
        ),
    ];
    for (kinds, value) in cases {
        let result = absorb(&kinds);
        let constants: Vec<u64> = result
            .iter()
            .filter_map(|kind| match kind {
                OpKind::Mov { src, width, .. } => Some(src.as_imm()? as u64 & width.mask()),
                _ => None,
            })
            .collect();
        assert_eq!(constants.len(), result.len(), "{result:#?}");
        assert!(constants.contains(&(value as u64)), "{result:#x?}");
    }
    // Four moves instead of three operations.
    let kinds = [
        wide.mov(3, I(0x1234_5000)),
        wide.xor(3, 3, I(0x7654_3210_0000_0fed)),
    ];
    assert_unchanged(Guest::RiscV, &kinds);
    // The first constant has another reader.
    let kinds = [
        wide.mov(3, I(0x1234_5000)),
        wide.add(4, 3, I(0x678)),
        wide.add(3, 3, I(0x321)),
    ];
    assert_unchanged(Guest::RiscV, &kinds);
}

#[test]
fn other_guests_keep_their_shifts() {
    for guest in [Guest::X86, Guest::Arm, Guest::Ebpf] {
        let ops = Ops {
            guest,
            width: OpWidth::W64,
        };
        assert_unchanged(guest, &[ops.shl(3, 0, I(3)), ops.add(3, 1, R(3))]);
    }
}
