//! Tests of what vector instructions of a region learn from the ones before.

use std::collections::{HashMap, HashSet};

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{BlockId, Condition, FunctionId, OpId, SourceArch, VReg, VirtualId};
use crate::ir::{SmirBlock, SmirFunction, Terminator, X86InstructionBytes};
use crate::lift::x86_64::X86_64Lifter;
use crate::lift::{LiftContext, SmirLifter};
use crate::lower::aarch64::{ResolvedTsoStrategy, X86A64RegionOptions, lower_x86_region};

use super::{host_has_afp, without_afp_for_test};

const VADDSD_XMM0_XMM0_XMM1: &[u8] = &[0xC5, 0xFB, 0x58, 0xC1];
const VADDPS_YMM0_YMM0_YMM1: &[u8] = &[0xC5, 0xFC, 0x58, 0xC1];
const VMOVAPS_YMM2_YMM0: &[u8] = &[0xC5, 0xFC, 0x28, 0xD0];
const VZEROALL: &[u8] = &[0xC5, 0xFC, 0x77];
const ADDSD_XMM0_XMM1: &[u8] = &[0xF2, 0x0F, 0x58, 0xC1];
const PSHUFB_XMM0_XMM1: &[u8] = &[0x66, 0x0F, 0x38, 0x00, 0xC1];
const POPCNT_EAX_ECX: &[u8] = &[0xF3, 0x0F, 0xB8, 0xC1];
const DEC_ECX: &[u8] = &[0xFF, 0xC9];

/// The host instructions of a region with `instructions` in one line. With
/// `is_loop`, JNZ to the first of them follows.
fn region(instructions: &[&[u8]], is_loop: bool) -> Vec<u32> {
    const ENTRY: u64 = 0x1000;
    const JNZ: &[u8] = &[0x75, 0x80];
    let mut lifter = X86_64Lifter::strict();
    let mut context = LiftContext::new(SourceArch::X86_64);
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), ENTRY);
    function.attrs.x86_instruction_retirement = true;
    let mut pc = ENTRY;
    let mut add_block = |id: BlockId, bytes: &[u8], ops: Vec<SmirOp>, terminator: Terminator| {
        let mut block = SmirBlock::new(id, pc);
        block.ops = ops;
        block.terminator = terminator;
        function.add_block(block);
        let source = X86InstructionBytes::new(bytes).expect("a valid length");
        function.x86_instruction_bytes.insert((id, pc), source);
        pc += bytes.len() as u64;
        pc
    };
    let mut next_pc = ENTRY;
    for (id, bytes) in (0..).zip(instructions) {
        let result = lifter.lift_insn(next_pc, bytes, &mut context);
        let ops = result.expect("the lifter knows the instruction").ops;
        let target = BlockId(id + 1);
        next_pc = add_block(BlockId(id), bytes, ops, Terminator::Branch { target });
    }
    let mut end = BlockId(instructions.len() as u32);
    if is_loop {
        let cond = VReg::Virtual(VirtualId(0));
        let kind = OpKind::TestCondition {
            dst: cond,
            cond: Condition::Ne,
        };
        let exit = BlockId(end.0 + 1);
        let terminator = Terminator::CondBranch {
            cond,
            true_target: BlockId(0),
            false_target: exit,
        };
        next_pc = add_block(
            end,
            JNZ,
            vec![SmirOp::new(OpId(0), next_pc, kind)],
            terminator,
        );
        end = exit;
    }
    let options = X86A64RegionOptions {
        exits: HashMap::from([(end, next_pc)]),
        callouts: HashSet::new(),
        no_memory: false,
        no_control_transfer: false,
        mode32: false,
        code_limit: None,
        apx: false,
        tbm: false,
        tso: ResolvedTsoStrategy::default(),
        jump_cache: true,
        exact_fp: false,
        expects_distances: false,
        recent_pages: false,
        scattered: Default::default(),
    };
    let region = lower_x86_region(&function, &options, &|_| None).expect("the region has code");
    assert!(region.refusals.is_empty(), "{:?}", region.refusals);
    let words = region.code.chunks_exact(4);
    words
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

/// Number of host instructions that `next` adds to a region, without those whose
/// number depends on addresses.
fn added(first: &[&[u8]], next: &[u8]) -> usize {
    // They align the constants behind the code.
    const NOP: u32 = 0xD503_201F;
    let count = |instructions: &[&[u8]]| {
        let code = region(instructions, false);
        code.iter()
            .filter(|word| **word != NOP && !is_movk(**word))
            .count()
    };
    count(&[first, &[next]].concat()) - count(first)
}

/// Whether the instruction is a MOVK. The address of the descriptor for a helper
/// takes one MOVZ, and a MOVK for each other halfword that is not zero, so their
/// number differs between two runs of the program.
fn is_movk(word: u32) -> bool {
    word & 0x7F80_0000 == 0x7280_0000
}

/// The host instructions from the target of the branch that ends an iteration
/// up to this branch.
fn iteration(instructions: &[&[u8]]) -> Vec<u32> {
    // TBZ X27, #63 if the next iteration finds each value in its register, and
    // otherwise B behind the moves.
    let distance = |word: u32| {
        if word & 0xfff8_001f == 0xb6f8_001b {
            Some(((word << 13) as i32 >> 18) as isize)
        } else if word & 0xfc00_0000 == 0x1400_0000 {
            Some(((word << 6) as i32 >> 6) as isize)
        } else {
            None
        }
    };
    let code = region(instructions, true);
    let (end, distance) = code
        .iter()
        .enumerate()
        .filter_map(|(index, word)| Some((index, distance(*word)?)))
        .find(|(_, distance)| *distance < 0)
        .expect("the loop has a branch to its head");
    code[end.checked_add_signed(distance).unwrap()..end].to_vec()
}

/// Loads of 16 bytes from the register state or from the constants.
fn vector_loads(code: &[u32]) -> usize {
    let is_load = |word: &&u32| {
        let is_field = *word & 0xffc0_03e0 == 0x3dc0_0380;
        let is_constant = *word & 0xff00_0000 == 0x9c00_0000;
        is_field || is_constant
    };
    code.iter().filter(is_load).count()
}

#[test]
fn a_register_is_cleared_once() {
    assert_register_is_cleared_once();
    without_afp_for_test(assert_register_is_cleared_once);
}

fn assert_register_is_cleared_once() {
    // VADDSD clears three parts, and VMOVAPS reads one of them.
    let again = added(&[VADDSD_XMM0_XMM0_XMM1], VADDSD_XMM0_XMM0_XMM1);
    if host_has_afp() {
        // On other hosts, ADDSD takes more instructions than VADDSD.
        assert_eq!(again, added(&[ADDSD_XMM0_XMM1], ADDSD_XMM0_XMM1));
    }
    let first = added(&[ADDSD_XMM0_XMM1], VADDSD_XMM0_XMM0_XMM1);
    assert!(first > again, "VADDSD adds {first} and then {again}");
    let copy = added(&[ADDSD_XMM0_XMM1], VMOVAPS_YMM2_YMM0);
    let copy_of_zero = added(&[VADDSD_XMM0_XMM0_XMM1], VMOVAPS_YMM2_YMM0);
    assert!(
        copy > copy_of_zero,
        "VMOVAPS adds {copy} instructions, with zeros {copy_of_zero}"
    );
}

#[test]
fn a_register_is_loaded_once() {
    if !host_has_afp() {
        println!("SKIP: the numbers apply to hosts with FEAT_AFP");
        return;
    }
    let loads = |instructions: &[&[u8]]| vector_loads(&region(instructions, false));
    assert_eq!(loads(&[VADDPS_YMM0_YMM0_YMM1]), 2);
    assert_eq!(loads(&[VADDPS_YMM0_YMM0_YMM1, VADDPS_YMM0_YMM0_YMM1]), 2);
    assert_eq!(loads(&[VADDPS_YMM0_YMM0_YMM1, VMOVAPS_YMM2_YMM0]), 2);
    assert_eq!(loads(&[VZEROALL, VADDPS_YMM0_YMM0_YMM1]), 0);
    assert_eq!(loads(&[PSHUFB_XMM0_XMM1, PSHUFB_XMM0_XMM1]), 0);
    // POPCNT overwrites the host register with the upper part of YMM0.
    assert_eq!(loads(&[VMOVAPS_YMM2_YMM0, VMOVAPS_YMM2_YMM0]), 1);
    let interrupted = [VMOVAPS_YMM2_YMM0, POPCNT_EAX_ECX, VMOVAPS_YMM2_YMM0];
    assert_eq!(loads(&interrupted), 2);
}

#[test]
fn a_loop_keeps_its_values_in_registers() {
    if !host_has_afp() {
        println!("SKIP: the numbers apply to hosts with FEAT_AFP");
        return;
    }
    let vector_instructions = |code: &[u32]| {
        let is_vector = |word: &&u32| *word >> 26 & 3 == 3;
        code.iter().filter(is_vector).count()
    };
    // Two additions, a store, and a move of the upper part to the register that
    // has it at the start of an iteration. The first iteration clears the rest.
    let sum = iteration(&[VADDPS_YMM0_YMM0_YMM1, DEC_ECX]);
    assert_eq!(vector_loads(&sum), 0);
    assert_eq!(vector_instructions(&sum), 4);
    let scalar_sum = iteration(&[VADDSD_XMM0_XMM0_XMM1, DEC_ECX]);
    assert_eq!(vector_instructions(&scalar_sum), 1);
    // AND with a constant in front of the table lookup.
    let shuffle = iteration(&[PSHUFB_XMM0_XMM1, DEC_ECX]);
    assert_eq!(vector_instructions(&shuffle), 2);
}
