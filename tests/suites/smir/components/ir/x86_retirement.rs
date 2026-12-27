//! Splitting blocks at instruction retirement for the interpreter and native lowerers.

use crate::smir::{
    ir::{
        SmirBlock, SmirFunction, Terminator, X86InstructionBytes,
        ops::{OpKind, SmirOp},
        split_x86_retirement,
        types::{BlockId, FunctionId, OpId},
        validate_x86_retirement,
    },
    lower::{SmirLowerer, aarch64::Aarch64Lowerer, x86_64::X86_64Lowerer},
    optimize::{OptLevel, optimize_function},
};
use std::collections::HashMap;

fn function() -> SmirFunction {
    let mut f = SmirFunction::new(FunctionId(0), BlockId(0), 0x100);
    f.attrs.x86_instruction_retirement = true;
    f.attrs.preserve_interpreter_frontiers = true;
    let mut b = SmirBlock::new(BlockId(0), 0x100);
    b.terminator = Terminator::Branch { target: BlockId(1) };
    f.add_block(b);
    let mut b = SmirBlock::new(BlockId(1), 0x101);
    b.terminator = Terminator::Return { values: vec![] };
    f.add_block(b);
    f.x86_instruction_bytes.insert(
        (BlockId(0), 0x100),
        X86InstructionBytes::new(&[0x90]).unwrap(),
    );
    f
}

#[test]
fn optimized_nop_keeps_its_observable_retirement_block() {
    let mut f = function();
    optimize_function(&mut f, OptLevel::O2);
    assert_eq!(f.blocks.len(), 2);
    assert!(f.blocks[0].ops.is_empty());
    assert!(validate_x86_retirement(&f, &HashMap::from([(BlockId(1), 0x101)])).is_ok());
}

#[test]
fn restores_eliminated_instruction_order_after_cross_instruction_block_merging() {
    let mut original = function();
    original.blocks[1].terminator = Terminator::Branch { target: BlockId(2) };
    original.x86_instruction_bytes.insert(
        (BlockId(1), 0x101),
        X86InstructionBytes::new(&[0x90]).unwrap(),
    );
    let mut frontier = SmirBlock::new(BlockId(2), 0x102);
    frontier.terminator = Terminator::Return { values: vec![] };
    original.add_block(frontier);
    let mut optimized = original.clone();
    optimized.attrs.x86_instruction_retirement = false;
    optimize_function(&mut optimized, OptLevel::O2);
    assert_eq!(optimized.blocks.len(), 2);
    split_x86_retirement(&mut optimized, &original).unwrap();
    assert_eq!(
        optimized
            .blocks
            .iter()
            .map(|b| b.guest_pc)
            .collect::<Vec<_>>(),
        vec![0x100, 0x101, 0x102]
    );
    assert_eq!(optimized.x86_instruction_bytes.len(), 2);
    let exits = HashMap::from([(BlockId(2), 0x102)]);
    assert!(validate_x86_retirement(&optimized, &exits).is_ok());
    let mut x86 = X86_64Lowerer::new();
    x86.set_native_exits(exits.clone());
    let mut a64 = Aarch64Lowerer::new();
    a64.set_native_exits(exits);
    x86.set_jit_fault_deopt_guards(true);
    let lowered = x86.lower_function(&optimized).unwrap();
    // Both guest NOPs have identities in SMIR. The first falls through without
    // emitting bytes, and the exit commits their combined count.
    let first = lowered.block_offsets[&BlockId(0)];
    let second = lowered.block_offsets[&BlockId(1)];
    let exit = lowered.block_offsets[&BlockId(2)];
    assert_eq!(first, second);
    let code = x86.finalize().unwrap();
    // PUSH RBP / MOV RBP,RSP / LEA RSP,[RSP+disp32], with no entry padding.
    assert_eq!(first - lowered.entry_offset, 12);
    assert_eq!(
        &code[first - 4..first],
        &(-(lowered.stack_size as i32)).to_le_bytes()
    );
    // An edge counts with LEA RCX,[RCX+disp8], and an exit with
    // LEA RDX,[RDX+disp8]. The exit has the only update.
    let updates: Vec<_> = code
        .windows(4)
        .enumerate()
        .filter(|(_, insn)| matches!(insn[..3], [0x48, 0x8d, 0x49 | 0x52]))
        .map(|(position, insn)| (position >= exit, insn[3]))
        .collect();
    assert_eq!(updates, [(true, 2)], "exit at {exit}: {code:02x?}");
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    {
        use crate::smir::lower::runtime::{ExecMem, GuestRegs};

        let mut registers = GuestRegs::default();
        registers.retired_count = 40;
        let executable = ExecMem::new(&code).unwrap();
        executable.run(lowered.entry_offset, &mut registers);
        assert_eq!((registers.exit_pc, registers.retired_count), (0x102, 42));
    }
    assert!(a64.lower_function(&optimized).is_ok());
}

#[test]
fn both_lowerers_reject_missing_ambiguous_and_cross_instruction_sources() {
    for case in 0..4 {
        let mut f = function();
        match case {
            0 => f.x86_instruction_bytes.clear(),
            1 => {
                f.x86_instruction_bytes.insert(
                    (BlockId(0), 0x101),
                    X86InstructionBytes::new(&[0x90]).unwrap(),
                );
            }
            2 => f.blocks[0]
                .ops
                .push(SmirOp::new(OpId(0), 0x102, OpKind::Nop)),
            3 => f.blocks[0].guest_pc = 0x102,
            _ => unreachable!(),
        }
        let exits = HashMap::from([(BlockId(1), 0x101)]);
        let mut x86 = X86_64Lowerer::new();
        x86.set_native_exits(exits.clone());
        let mut a64 = Aarch64Lowerer::new();
        a64.set_native_exits(exits);
        assert!(x86.lower_function(&f).is_err(), "case{case}");
        assert!(a64.lower_function(&f).is_err(), "case{case}");
    }
}
