//! The code of loops with two copies.

use super::*;
use crate::ir::Terminator;
use crate::ir::ops::{ArmHostAccess, ArmWriteback, OpKind, SmirOp};
use crate::ir::types::{
    Address, ArchReg, ArmReg, DispSize, FunctionId, MemWidth, OpId, SignExtend, SrcOperand, VReg,
};
use crate::lower::SmirLowerer;
use crate::lower::aarch64::A64LinkedRegion;

const START: BlockId = BlockId(0);
const EXIT: BlockId = BlockId(1);

fn x(number: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
}

fn load(addr: Address, width: MemWidth) -> OpKind {
    OpKind::Load {
        dst: x(0),
        addr,
        width,
        sign: SignExtend::Zero,
    }
}

fn add(register: u8, value: i64) -> OpKind {
    OpKind::Add {
        dst: x(register),
        src1: x(register),
        src2: SrcOperand::Imm(value),
        width: OpWidth::W64,
        flags: crate::ir::flags::FlagUpdate::None,
    }
}

/// The words of a loop with these operations that ends when X9 is 0, up to its
/// slow copy.
fn lower(operations: &[OpKind]) -> Vec<u32> {
    let end = Terminator::CondBranch {
        cond: x(9),
        true_target: START,
        false_target: EXIT,
    };
    lower_loop(operations, end)
}

/// The words of a loop with these operations and this end, up to its slow copy.
fn lower_loop(operations: &[OpKind], end: Terminator) -> Vec<u32> {
    let mut block = SmirBlock::new(START, 0x1000);
    for (index, kind) in operations.iter().enumerate() {
        let pc = 0x1000 + 4 * index as u64;
        block.push_op(SmirOp::new(OpId(index as u16), pc, kind.clone()));
    }
    block.set_terminator(end);
    let mut function = SmirFunction::new(FunctionId(0), START, 0x1000);
    function.blocks = vec![block, SmirBlock::new(EXIT, 0x2000)];

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_mem_helpers(true);
    lowerer.set_atomic_pair_helpers(true);
    lowerer.set_fast_tlb(true);
    lowerer.set_budgeted_native_exit_edges(true);
    lowerer.set_native_exits([(EXIT, 0x2000)].into());
    lowerer.set_native_exit_edges([((START, START), 0x1000)].into());
    lowerer.set_block_insn_counts([(START, 3)].into(), false);
    lowerer.set_linked_region(A64LinkedRegion {
        entry_pc: 0x1000,
        longest_pass: 3,
        ..Default::default()
    });
    let result = lowerer.lower_function(&function).expect("lower the loop");
    let code = lowerer.finalize().expect("finalize the code");
    // The maps name the blocks of the function again.
    assert_eq!(lowerer.block_insn_counts, [(START, 3)].into());
    assert_eq!(lowerer.native_exit_edges.len(), 1);
    code[..result.block_offsets[&START]]
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn at(base: u8, offset: i64) -> Address {
    Address::BaseOffset {
        base: x(base),
        offset,
        disp_size: DispSize::Auto,
    }
}

/// Number of TLB entries that the words read.
fn probes(words: &[u32]) -> usize {
    let is_probe = |word: &&u32| *word & 0xffff_8000 == 0xa940_0000; // ldp x, x, [x]
    words.iter().filter(is_probe).count()
}

/// Number of words that are `expected` with any base register.
fn uses(words: &[u32], expected: u32) -> usize {
    let is_use = |word: &&u32| *word & !(0x1f << 5) == expected;
    words.iter().filter(is_use).count()
}

#[test]
fn an_access_takes_one_instruction() {
    let indexed = Address::BaseIndexScale {
        base: Some(x(1)),
        index: x(2),
        scale: 8,
        disp: 0,
        disp_size: DispSize::Auto,
    };
    let pair = OpKind::LoadPair {
        dst1: x(3),
        dst2: x(4),
        addr: at(1, -16),
        width: MemWidth::B8,
    };
    for (operations, expected) in [
        // ldr x0, [pin, x1]: the pin is the distance to the guest address.
        (
            vec![load(Address::Direct(x(1)), MemWidth::B8), add(1, 8)],
            0xf861_6800,
        ),
        // ldr x0, [pin, x2, lsl #3]: the pin contains X1.
        (vec![load(indexed, MemWidth::B8), add(2, 1)], 0xf862_7800),
        // ldrb w0, [pin, #9]
        (vec![load(at(1, 9), MemWidth::B1)], 0x3940_2400),
        // ldp x3, x4, [pin, #-16]
        (vec![pair], 0xa97f_1003),
    ] {
        let words = lower(&operations);
        assert_eq!(probes(&words), 1, "{words:#010x?}");
        let found = uses(&words, expected);
        assert_eq!(found, 1, "{expected:#010x}: {words:#010x?}");
    }
}

#[test]
fn an_access_in_its_encoding_uses_the_translation() {
    let access = |host, address, writeback: Option<i64>| {
        OpKind::ArmHostAccess(ArmHostAccess {
            host,
            address,
            writeback: writeback.map(|bytes| ArmWriteback {
                register: x(1),
                amount: SrcOperand::Imm(bytes),
            }),
            unprivileged: false,
        })
    };
    let indexed = Address::BaseIndexScale {
        base: Some(x(1)),
        index: x(2),
        scale: 4,
        disp: 0,
        disp_size: DispSize::Auto,
    };
    for (operations, expected) in [
        // ldr s0, [pin, x2, lsl #2]
        (
            vec![access(0xbd40_0000, indexed, None), add(2, 1)],
            0xbc62_7800,
        ),
        // str h3, [pin, #6]
        (vec![access(0x7d00_0003, at(1, 6), None)], 0x7d00_0c03),
        // ld1 {v0.16b}, [host address], after which X1 grows
        (
            vec![access(0x4c40_7000, Address::Direct(x(1)), Some(16))],
            0x4c40_7000,
        ),
    ] {
        let words = lower(&operations);
        assert_eq!(probes(&words), 1, "{words:#010x?}");
        let found = uses(&words, expected);
        assert_eq!(found, 1, "{expected:#010x}: {words:#010x?}");
    }
}

#[test]
fn a_pass_of_the_fast_copy_has_one_check() {
    let words = lower(&[load(Address::Direct(x(1)), MemWidth::B8), add(1, 8)]);
    // cbnz x9 is the end of the loop.
    let end = words
        .iter()
        .position(|word| word & 0xff80_001f == 0xb580_0009)
        .expect("a loop");
    let distance = ((words[end] << 8) as i32 >> 13) as isize;
    let pass = &words[end.wrapping_add_signed(distance)..=end];
    // ldr, add, the retirement count, cbz count, sub count and cbnz
    assert_eq!(pass.len(), 6, "{words:#010x?}");
    let is_branch = |word: &&u32| *word & 0x7e00_0000 == 0x3400_0000;
    assert_eq!(pass.iter().filter(is_branch).count(), 2, "{words:#010x?}");
}

#[test]
fn a_table_in_two_pages_needs_both_translations() {
    let table = |disp| Address::BaseIndexScale {
        base: Some(x(1)),
        index: x(2),
        scale: 4,
        disp,
        disp_size: DispSize::Auto,
    };
    let mask = |bits| OpKind::And {
        dst: x(2),
        src1: x(3),
        src2: SrcOperand::Imm(bits),
        width: OpWidth::W64,
        flags: crate::ir::flags::FlagUpdate::None,
    };
    let lookup = |bits, disp| lower(&[mask(bits), load(table(disp), MemWidth::B4)]);
    assert_eq!(probes(&lookup(0xff, 0)), 2);
    assert_eq!(probes(&lookup(0xf, 0)), 1);
    // Without a bound there is no fast copy.
    assert_eq!(probes(&lookup(0xffff, 0)), 0);
}

#[test]
fn a_loop_through_an_address_in_a_register_has_one_copy() {
    let operations = [
        load(Address::Direct(x(1)), MemWidth::B8),
        add(1, 8),
        OpKind::Xor {
            dst: VReg::virt(0),
            src1: x(2),
            src2: SrcOperand::Imm64(0x1000),
            width: OpWidth::W64,
            flags: crate::ir::flags::FlagUpdate::None,
        },
    ];
    let end = |true_target, false_target| Terminator::CondBranch {
        cond: VReg::virt(0),
        true_target,
        false_target,
    };
    assert_eq!(probes(&lower_loop(&operations, end(EXIT, START))), 0);
    // A comparison of the guest.
    assert_eq!(probes(&lower_loop(&operations, end(START, EXIT))), 1);
}

#[test]
fn an_interpreted_instruction_keeps_the_loop_as_it_is() {
    let execute = OpKind::ArmRuntime(crate::ir::ops::ArmRuntimeOp::Execute {
        raw: 0xd503_201f,
        target: None,
    });
    let access = load(Address::Direct(x(1)), MemWidth::B8);
    assert_eq!(probes(&lower(&[access.clone(), add(1, 8), execute])), 0);
    // So does a loop that leaves no host register for the count.
    let names = (0..=27).filter(|&number| number != 9 && number != 18);
    let mut operations: Vec<OpKind> = names.map(|number| add(number, 1)).collect();
    operations.insert(0, access);
    assert_eq!(probes(&lower(&operations)), 0);
}
