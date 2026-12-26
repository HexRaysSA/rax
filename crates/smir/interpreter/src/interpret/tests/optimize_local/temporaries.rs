//! Arm operations over virtual registers, and addresses that they compute.

use rax_smir::ir::SmirFunction;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::memory::{FlatMemory, SmirMemory};
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, DispSize, ExtendOp, MemWidth, OpWidth, ShiftOp, SignExtend,
    SrcOperand, VReg,
};
use rax_smir::optimize::{RegionContract, run_passes};

use super::{BOUNDARIES, Guest, function};
use crate::context::ExitReason;
use crate::interpret::{BlockResult, SmirInterpreter};

const W32: OpWidth = OpWidth::W32;
const W64: OpWidth = OpWidth::W64;
const SP: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Sp));

/// Passes that the cases combine.
const PASSES: [&str; 4] = [
    "scalar-simplification",
    "copy-propagation",
    "folded-addresses",
    "dead-code",
];

fn x(index: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(index)))
}

fn v(index: u32) -> VReg {
    VReg::virt(index)
}

fn zero_extend(dst: VReg, src: VReg, from_width: OpWidth) -> OpKind {
    OpKind::ZeroExtend {
        dst,
        src,
        from_width,
        to_width: W64,
    }
}

fn sign_extend(dst: VReg, src: VReg, from_width: OpWidth) -> OpKind {
    OpKind::SignExtend {
        dst,
        src,
        from_width,
        to_width: W64,
    }
}

fn shl(dst: VReg, src: VReg, amount: i64) -> OpKind {
    OpKind::Shl {
        dst,
        src,
        amount: SrcOperand::Imm(amount),
        width: W64,
        flags: FlagUpdate::None,
    }
}

fn add(dst: VReg, src1: VReg, src2: SrcOperand) -> OpKind {
    OpKind::Add {
        dst,
        src1,
        src2,
        width: W64,
        flags: FlagUpdate::None,
    }
}

fn sub(dst: VReg, src1: VReg, src2: SrcOperand) -> OpKind {
    OpKind::Sub {
        dst,
        src1,
        src2,
        width: W64,
        flags: FlagUpdate::None,
    }
}

fn copy(dst: VReg, src: VReg, width: OpWidth) -> OpKind {
    OpKind::Mov {
        dst,
        src: SrcOperand::Reg(src),
        width,
    }
}

fn reg(register: VReg) -> SrcOperand {
    SrcOperand::Reg(register)
}

fn imm(value: i64) -> SrcOperand {
    SrcOperand::Imm(value)
}

fn shifted(reg: VReg, amount: u8) -> SrcOperand {
    SrcOperand::Shifted {
        reg,
        shift: ShiftOp::Lsl,
        amount,
    }
}

fn extended(reg: VReg, extend: ExtendOp, shift: u8) -> SrcOperand {
    SrcOperand::Extended { reg, extend, shift }
}

fn load(dst: VReg, addr: Address) -> OpKind {
    OpKind::Load {
        dst,
        addr,
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    }
}

fn offset(base: VReg, offset: i64) -> Address {
    Address::BaseOffset {
        base,
        offset,
        disp_size: DispSize::Auto,
    }
}

fn indexed(base: VReg, index: VReg, scale: u8, disp: i32) -> Address {
    Address::BaseIndexScale {
        base: Some(base),
        index,
        scale,
        disp,
        disp_size: DispSize::Auto,
    }
}

/// Registers, memory and exit after a run with X0 to X2 and SP set to `inputs`.
fn run(function: &SmirFunction, inputs: [u64; 4]) -> (Vec<u64>, Vec<u8>, String) {
    const SIZE: usize = 0x400;
    let mut context = Guest::Arm.context();
    for index in 0..8u8 {
        let other = 0x0101_0101_0101_0101 * u64::from(index);
        let value = inputs[..3].get(usize::from(index)).copied();
        context.write_vreg(x(index), value.unwrap_or(other));
    }
    context.write_vreg(SP, inputs[3]);
    let mut memory = FlatMemory::new(SIZE);
    let data: Vec<u8> = (0..SIZE)
        .map(|index| (index * 7 + index / 256) as u8)
        .collect();
    memory.load(0, &data);
    let block = &function.blocks[0];
    let exit = SmirInterpreter::new().execute_block(&mut context, &mut memory, block);
    let is_expected = matches!(
        exit,
        BlockResult::Exit(ExitReason::Halt | ExitReason::MemoryFault { .. })
    );
    assert!(is_expected, "{exit:?}");
    let registers = (0..8).map(x).chain([SP]);
    let registers = registers.map(|register| context.read_vreg(register));
    let registers = registers.collect();
    let mut contents = vec![0; SIZE];
    memory
        .read(0, &mut contents)
        .expect("the memory is readable");
    (registers, contents, format!("{exit:?}"))
}

/// Optimize `kinds`, compare both forms over boundary operands and over
/// operands that address the memory, and compare the operations with
/// `expected`.
#[track_caller]
fn check(kinds: &[OpKind], expected: &[OpKind]) {
    let original = function(kinds);
    let mut optimized = original.clone();
    for _ in 0..3 {
        run_passes(&mut optimized, &PASSES, &RegionContract::default())
            .expect("the passes are registered");
    }
    let result: Vec<OpKind> = optimized.blocks[0]
        .ops
        .iter()
        .map(|op| op.kind.clone())
        .collect();
    let small = [0, 1, 3, 8, 0x21, 0x40];
    let inputs = BOUNDARIES.iter().chain(&small);
    for &first in inputs.clone() {
        for &second in inputs.clone() {
            for sp in [0x100, first.wrapping_neg(), u64::MAX - 7] {
                let inputs = [first, second, first ^ second, sp];
                assert_eq!(
                    run(&optimized, inputs),
                    run(&original, inputs),
                    "inputs {inputs:x?}\n{kinds:#?}\nbecame\n{result:#?}"
                );
            }
        }
    }
    assert_eq!(format!("{result:#?}"), format!("{expected:#?}"));
}

#[test]
fn an_index_register_becomes_part_of_the_address() {
    for scale in 0..4u8 {
        let mut kinds = vec![zero_extend(v(0), x(1), W64)];
        let index = if scale == 0 {
            v(0)
        } else {
            kinds.push(shl(v(1), v(0), i64::from(scale)));
            v(1)
        };
        kinds.push(add(v(2), x(0), reg(index)));
        kinds.push(load(x(3), Address::Direct(v(2))));
        check(&kinds, &[load(x(3), indexed(x(0), x(1), 1 << scale, 0))]);

        kinds.pop();
        kinds.push(load(x(3), offset(v(2), -8)));
        check(&kinds, &[load(x(3), indexed(x(0), x(1), 1 << scale, -8))]);
    }
}

#[test]
fn a_known_index_becomes_a_displacement() {
    let constant = OpKind::Mov {
        dst: x(1),
        src: imm(3),
        width: W64,
    };
    check(
        &[
            constant.clone(),
            zero_extend(v(0), x(1), W64),
            shl(v(1), v(0), 3),
            add(v(2), x(0), reg(v(1))),
            load(x(3), offset(v(2), 8)),
        ],
        &[constant, load(x(3), offset(x(0), 32))],
    );
}

#[test]
fn an_extended_index_becomes_an_operand_of_the_sum() {
    for (is_signed, extend) in [(false, ExtendOp::Uxtw), (true, ExtendOp::Sxtw)] {
        for amount in 0..=4u8 {
            let extension = if is_signed {
                sign_extend(v(0), x(1), W32)
            } else {
                zero_extend(v(0), x(1), W32)
            };
            let mut kinds = vec![extension];
            let index = if amount == 0 {
                v(0)
            } else {
                kinds.push(shl(v(1), v(0), i64::from(amount)));
                v(1)
            };
            let operand = extended(x(1), extend, amount);
            let sum = add(v(2), x(0), reg(index));
            let access = load(x(3), Address::Direct(v(2)));
            check(
                &[kinds.clone(), vec![sum, access.clone()]].concat(),
                &[add(v(2), x(0), operand.clone()), access],
            );
            check(
                &[kinds.clone(), vec![sub(x(4), x(0), reg(index))]].concat(),
                &[sub(x(4), x(0), operand)],
            );
        }
    }
}

#[test]
fn a_long_shift_stays_a_shifted_operand() {
    check(
        &[
            zero_extend(v(0), x(1), W64),
            shl(v(1), v(0), 4),
            add(v(2), x(0), reg(v(1))),
            load(x(3), Address::Direct(v(2))),
        ],
        &[
            add(v(2), x(0), shifted(x(1), 4)),
            load(x(3), Address::Direct(v(2))),
        ],
    );
}

#[test]
fn a_written_back_base_needs_no_temporary() {
    let pair = |addr: Address| OpKind::StorePair {
        src1: x(4),
        src2: x(5),
        addr,
        width: MemWidth::B8,
    };
    for base in [SP, x(0)] {
        check(
            &[
                add(v(0), base, imm(-16)),
                pair(Address::Direct(v(0))),
                copy(base, v(0), W64),
            ],
            &[pair(offset(base, -16)), add(base, base, imm(-16))],
        );
    }
    // Post-index: the access already uses the base.
    check(
        &[
            load(x(3), Address::Direct(x(0))),
            add(v(0), x(0), reg(x(1))),
            copy(x(0), v(0), W64),
        ],
        &[
            load(x(3), Address::Direct(x(0))),
            add(x(0), x(0), reg(x(1))),
        ],
    );
}

#[test]
fn an_overwritten_base_keeps_the_temporary() {
    // The load replaces the base before the write-back.
    let kinds = [
        add(v(0), x(0), imm(8)),
        load(x(0), Address::Direct(v(0))),
        copy(x(4), v(0), W64),
    ];
    check(
        &kinds,
        &[
            add(v(0), x(0), imm(8)),
            load(x(0), offset(x(0), 8)),
            copy(x(4), v(0), W64),
        ],
    );
}

#[test]
fn a_pair_does_not_get_an_index_register() {
    let kinds = [
        add(v(0), x(0), reg(x(1))),
        OpKind::LoadPair {
            dst1: x(4),
            dst2: x(5),
            addr: Address::Direct(v(0)),
            width: MemWidth::B8,
        },
    ];
    check(&kinds, &kinds);
}

#[test]
fn a_long_product_is_accumulated_in_one_operation() {
    for is_signed in [false, true] {
        let extension = |dst, src| {
            if is_signed {
                sign_extend(dst, src, W32)
            } else {
                zero_extend(dst, src, W32)
            }
        };
        let product = if is_signed {
            OpKind::MulS {
                dst_lo: v(2),
                dst_hi: None,
                src1: v(0),
                src2: reg(v(1)),
                width: W64,
                flags: FlagUpdate::None,
            }
        } else {
            OpKind::MulU {
                dst_lo: v(2),
                dst_hi: None,
                src1: v(0),
                src2: reg(v(1)),
                width: W64,
                flags: FlagUpdate::None,
            }
        };
        let operands = [extension(v(0), x(0)), extension(v(1), x(1)), product];
        check(
            &[operands.to_vec(), vec![add(x(3), x(2), reg(v(2)))]].concat(),
            &[
                operands[0].clone(),
                operands[1].clone(),
                OpKind::MulAdd {
                    dst: x(3),
                    acc: x(2),
                    src1: v(0),
                    src2: v(1),
                    width: W64,
                },
            ],
        );
        check(
            &[operands.to_vec(), vec![sub(x(3), x(2), reg(v(2)))]].concat(),
            &[
                operands[0].clone(),
                operands[1].clone(),
                OpKind::MulSub {
                    dst: x(3),
                    acc: x(2),
                    src1: v(0),
                    src2: v(1),
                    width: W64,
                },
            ],
        );
    }
}

#[test]
fn a_move_with_keep_of_a_known_value_is_a_constant() {
    for width in [W32, W64] {
        let build = |value: i64| {
            vec![
                OpKind::Mov {
                    dst: x(3),
                    src: imm(value),
                    width,
                },
                OpKind::And {
                    dst: v(0),
                    src1: x(3),
                    src2: imm(!0xffff_0000),
                    width,
                    flags: FlagUpdate::None,
                },
                OpKind::Or {
                    dst: x(3),
                    src1: v(0),
                    src2: imm(0x1234_0000),
                    width,
                    flags: FlagUpdate::None,
                },
            ]
        };
        check(
            &build(0x5678),
            &[OpKind::Mov {
                dst: x(3),
                src: imm(0x1234_5678),
                width,
            }],
        );
    }
}
